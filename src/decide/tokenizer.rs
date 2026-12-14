//! Byte-level BPE for the Qwen3.5 vocabulary (tokenizer.json), enough to
//! reproduce `tokenizer(text, add_special_tokens=False)` exactly for the
//! strings Clef sees: added (special) tokens are split out first, then the
//! Qwen2 pre-tokenizer regex (hand-rolled, no regex crate), byte-level
//! mapping, and rank-ordered merges. NFC normalization is limited to kana +
//! combining (semi-)voiced marks; OCR output is already composed.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// (left id, right id) → (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Added tokens, longest first, for greedy splitting.
    added: Vec<(String, u32)>,
    /// byte → id of its byte-level char.
    byte_ids: [u32; 256],
    byte_chars: [char; 256],
}

#[derive(Deserialize)]
struct TokenizerJson {
    model: ModelJson,
    added_tokens: Vec<AddedJson>,
}

#[derive(Deserialize)]
struct ModelJson {
    vocab: HashMap<String, u32>,
    merges: Vec<MergeJson>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeJson {
    Pair([String; 2]),
    Joined(String),
}

#[derive(Deserialize)]
struct AddedJson {
    id: u32,
    content: String,
}

/// GPT-2 bytes_to_unicode: printable latin-1 bytes map to themselves, the
/// rest to U+0100.. in order.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let json: TokenizerJson = serde_json::from_slice(&raw).context("parsing tokenizer.json")?;
        let vocab = json.model.vocab;
        let mut merges = HashMap::with_capacity(json.model.merges.len());
        for (rank, m) in json.model.merges.into_iter().enumerate() {
            let (a, b) = match m {
                MergeJson::Pair([a, b]) => (a, b),
                MergeJson::Joined(s) => {
                    let (a, b) = s.split_once(' ').ok_or_else(|| anyhow!("bad merge entry"))?;
                    (a.to_string(), b.to_string())
                }
            };
            let (Some(&ia), Some(&ib)) = (vocab.get(&a), vocab.get(&b)) else { continue };
            let Some(&im) = vocab.get(&format!("{a}{b}")) else { continue };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }
        let mut added: Vec<(String, u32)> = json.added_tokens.into_iter().map(|a| (a.content, a.id)).collect();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let chars = byte_chars();
        let mut byte_ids = [0u32; 256];
        for (b, c) in chars.iter().enumerate() {
            byte_ids[b] = *vocab
                .get(&c.to_string())
                .ok_or_else(|| anyhow!("tokenizer vocab lacks byte {b}"))?;
        }
        Ok(Self { vocab, merges, added, byte_ids, byte_chars: chars })
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied().or_else(|| self.added.iter().find(|(c, _)| c == s).map(|(_, id)| *id))
    }

    /// `tokenizer(text, add_special_tokens=False).input_ids`
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let text = compose_kana(text);
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut rest = text.as_str();
        while !rest.is_empty() {
            // Earliest added-token occurrence (longest wins at equal start).
            let mut hit: Option<(usize, usize, u32)> = None;
            for (content, id) in &self.added {
                if let Some(pos) = rest.find(content.as_str())
                    && hit.is_none_or(|(p, _, _)| pos < p)
                {
                    hit = Some((pos, content.len(), *id));
                }
            }
            match hit {
                Some((pos, len, id)) => {
                    self.encode_plain(&rest[..pos], &mut out);
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pre_tokenize(text) {
            self.bpe(piece, out);
        }
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut word: Vec<u32> = piece.bytes().map(|b| self.byte_ids[b as usize]).collect();
        if word.len() > 1 {
            // Whole piece in the vocab: done (common for words).
            let mapped: String = piece.bytes().map(|b| self.byte_chars[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&mapped) {
                out.push(id);
                return;
            }
        }
        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..word.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(word[i], word[i + 1]))
                    && best.is_none_or(|(_, r, _)| rank < r)
                {
                    best = Some((i, rank, merged));
                }
            }
            let Some((at, _, merged)) = best else { break };
            // Apply every occurrence of this pair, left to right.
            let pair = (word[at], word[at + 1]);
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && (word[i], word[i + 1]) == pair {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(word[i]);
                    i += 1;
                }
            }
            word = next;
        }
        out.extend(word);
    }
}

/// NFC for the one decomposition OCR/game text can plausibly contain:
/// kana followed by U+3099 / U+309A.
fn compose_kana(text: &str) -> String {
    if !text.contains(['\u{3099}', '\u{309A}']) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let mark = chars.peek().copied();
        let composed = match mark {
            Some('\u{3099}') => voiced(c),
            Some('\u{309A}') => semi_voiced(c),
            _ => None,
        };
        match composed {
            Some(v) => {
                out.push(v);
                chars.next();
            }
            None => out.push(c),
        }
    }
    out
}

fn voiced(c: char) -> Option<char> {
    let u = c as u32;
    // Katakana blocks mirror hiragana at +0x60.
    let h = if (0x30A0..0x3100).contains(&u) { u - 0x60 } else { u };
    let ok = ((0x304B..=0x3061).contains(&h) && (h - 0x304B) % 2 == 0)
        || ((0x3064..=0x3068).contains(&h) && (h - 0x3064) % 2 == 0)
        || ((0x306F..=0x307B).contains(&h) && (h - 0x306F) % 3 == 0);
    match c {
        'う' => Some('ゔ'),
        'ウ' => Some('ヴ'),
        'ゝ' => Some('ゞ'),
        'ヽ' => Some('ヾ'),
        'ワ' => Some('ヷ'),
        'ヰ' => Some('ヸ'),
        'ヱ' => Some('ヹ'),
        'ヲ' => Some('ヺ'),
        _ if ok => char::from_u32(u + 1),
        _ => None,
    }
}

fn semi_voiced(c: char) -> Option<char> {
    let u = c as u32;
    let h = if (0x30A0..0x3100).contains(&u) { u - 0x60 } else { u };
    if (0x306F..=0x307B).contains(&h) && (h - 0x306F) % 3 == 0 { char::from_u32(u + 2) } else { None }
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// Splits like the Qwen2 regex
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pre_tokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < n {
        let end = match_at(&chars, i);
        debug_assert!(end > i);
        pieces.push(&text[byte_at(i)..byte_at(end)]);
        i = end;
    }
    pieces
}

fn match_at(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    let c = |k: usize| chars[k].1;
    // 1. contractions
    if c(i) == '\'' && i + 1 < n {
        let lower = |k: usize| if k < n { c(k).to_lowercase().next().unwrap_or(c(k)) } else { '\0' };
        let (a, b) = (lower(i + 1), lower(i + 2));
        match a {
            's' | 't' | 'm' | 'd' => return i + 2,
            'r' | 'v' if b == 'e' => return i + 3,
            'l' if b == 'l' => return i + 3,
            _ => {}
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
        let mut j = i;
        let first = c(i);
        if first != '\r' && first != '\n' && !is_letter(first) && !is_number(first) && i + 1 < n && is_letter(c(i + 1)) {
            j = i + 1;
        }
        if is_letter(c(j)) {
            let mut k = j;
            while k < n && is_letter(c(k)) {
                k += 1;
            }
            return k;
        }
    }
    // 3. \p{N}
    if is_number(c(i)) {
        return i + 1;
    }
    // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    {
        let other = |ch: char| !ch.is_whitespace() && !is_letter(ch) && !is_number(ch);
        let mut j = i;
        if c(i) == ' ' && i + 1 < n && other(c(i + 1)) {
            j = i + 1;
        }
        if other(c(j)) {
            let mut k = j;
            while k < n && other(c(k)) {
                k += 1;
            }
            while k < n && (c(k) == '\r' || c(k) == '\n') {
                k += 1;
            }
            return k;
        }
    }
    // whitespace alternatives
    if c(i).is_whitespace() {
        let mut j = i;
        while j < n && c(j).is_whitespace() {
            j += 1;
        }
        // 5. \s*[\r\n]+ : up to the last newline in the run
        if let Some(p) = (i..j).rev().find(|&k| c(k) == '\r' || c(k) == '\n') {
            return p + 1;
        }
        // 6. \s+(?!\S)
        if j == n {
            return j;
        }
        if j - 1 > i {
            return j - 1;
        }
        // 7. \s+
        return j;
    }
    // Unreachable for valid input: every char is a letter, number,
    // whitespace or "other". Consume one char to stay total.
    i + 1
}
