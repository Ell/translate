use crate::config;
use anyhow::Result;
use image::RgbaImage;

#[derive(Debug, Clone)]
pub struct OcrBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub text: String,
    pub confidence: f32,
}

pub trait Ocr: Send + Sync {
    fn run(&self, img: &RgbaImage) -> Result<Vec<OcrBox>>;
    /// Where the (main) models run: "cuda" or "cpu".
    fn device(&self) -> &'static str;
}

/// Load the OCR backend and run one warm-up inference per session.
/// Blocking (model load + CUDA init); call off the UI thread.
pub fn build(cfg: &config::Ocr) -> Result<Box<dyn Ocr>> {
    match cfg.language.as_str() {
        "en" => Ok(Box::new(crate::ocr_en::EnglishOcr::new(cfg)?)),
        _ => Ok(Box::new(crate::ocr_meiki::MeikiOcr::new(cfg)?)),
    }
}

/// True when `s` holds real source-language text worth showing / reading:
/// "en" = at least one Latin word of two or more letters (not a lone UI
/// glyph, digits or punctuation); anything else = `has_japanese`.
pub fn has_source_text(s: &str, language: &str) -> bool {
    if language != "en" {
        return has_japanese(s);
    }
    s.split(|c: char| !c.is_alphabetic())
        .any(|w| w.chars().count() >= 2 && w.chars().all(is_latin_letter))
}

/// A letter of the Latin script (ASCII, Latin-1 / Extended-A/B, IPA,
/// Extended Additional, fullwidth).
fn is_latin_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
        || (c.is_alphabetic()
            && matches!(c as u32, 0xC0..=0x24F | 0x1E00..=0x1EFF | 0xFF21..=0xFF3A | 0xFF41..=0xFF5A))
}

/// True when the string contains at least one hiragana / katakana / kanji /
/// half-width katakana character. The middle dot and long-vowel mark
/// (・ ー ･ ｰ) don't count: they show up in our own English overlay text.
pub fn has_japanese(s: &str) -> bool {
    s.chars().any(|c| {
        let cp = c as u32;
        if matches!(cp, 0x30FB | 0x30FC | 0xFF65 | 0xFF70) {
            return false;
        }
        (0x3040..=0x309F).contains(&cp)        // hiragana
            || (0x30A0..=0x30FF).contains(&cp) // katakana
            || (0x31F0..=0x31FF).contains(&cp) // katakana phonetic extensions
            || (0x3400..=0x4DBF).contains(&cp) // CJK extension A
            || (0x4E00..=0x9FFF).contains(&cp) // CJK unified ideographs (kanji)
            || (0xF900..=0xFAFF).contains(&cp) // CJK compatibility ideographs
            || (0x20000..=0x2FFFF).contains(&cp) // CJK extensions B..
            || (0xFF65..=0xFF9F).contains(&cp) // half-width katakana
    })
}

// A box at least VERTICAL_ASPECT times taller than wide is a tategaki
// column.
const VERTICAL_ASPECT: f32 = 1.5;

/// The geometric half of `is_vertical`. The OCR backend sends exactly the
/// detector boxes this accepts to its vertical recognizer (when one is
/// configured).
pub fn is_vertical_rect(w: u32, h: u32) -> bool {
    h as f32 >= VERTICAL_ASPECT * w as f32
}

/// True for a vertical (tategaki) text column: a box at least 1.5× taller
/// than wide (the backend's routing rule, `is_vertical_rect`) holding two
/// or more characters (a single character has no orientation, e.g. a
/// narrow "!" in horizontal text). A paragraph merged from many columns can
/// end up wider than tall and then reads as horizontal here.
pub fn is_vertical(b: &OcrBox) -> bool {
    is_vertical_rect(b.w, b.h) && b.text.chars().nth(1).is_some()
}

// A box with at most NAMEPLATE_CHARS characters that is less than
// NAMEPLATE_ASPECT line heights wide reads as a name plate / menu label
// (scale-free, so it holds at any resolution).
const NAMEPLATE_CHARS: usize = 6;
const NAMEPLATE_ASPECT: u32 = 7;

fn is_nameplate_like(b: &OcrBox) -> bool {
    b.text.chars().count() <= NAMEPLATE_CHARS && b.w < NAMEPLATE_ASPECT * b.h.max(1)
}

fn ends_sentence(s: &str) -> bool {
    s.trim_end().chars().last().is_some_and(|c| {
        matches!(
            c,
            '。' | '！' | '？' | '!' | '?' | '」' | '』' | '︒' | '︕' | '︖' | '﹂' | '﹄'
        )
    })
}

fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}

fn is_kana(c: char) -> bool {
    ('\u{3040}'..='\u{30FF}').contains(&c) || ('\u{FF66}'..='\u{FF9F}').contains(&c)
}

/// A line opening a quote — 「『（(【, or a speaker's `name「` (up to six
/// non-hiragana characters, optional colon) — starts a new utterance.
fn starts_paragraph(s: &str) -> bool {
    let t: Vec<char> = s.trim_start().chars().take(9).collect();
    match t.first() {
        None => return false,
        Some('「' | '『' | '（' | '(' | '【') => return true,
        Some(_) => {}
    }
    let name = t
        .iter()
        .take_while(|&&c| !is_hiragana(c) && !matches!(c, '「' | '」' | '『' | '』' | '。' | '、'))
        .count();
    let quote = t.get(name) == Some(&'「');
    quote && ((1..=6).contains(&name) || (name == 7 && matches!(t[6], ':' | '：')))
}

/// A line ending in a closing quote ends its utterance, unless the next line
/// carries on the sentence (「…」と言った, 「…」って, 「…」、).
fn ends_quote(s: &str) -> bool {
    s.trim_end().ends_with(['」', '』'])
}

fn continues_quote(s: &str) -> bool {
    s.starts_with(['と', 'っ', '、'])
}

/// The paragraph so far has an open 「『（ without its closing bracket.
fn unclosed_quote(s: &str) -> bool {
    let n = |set: &[char]| s.chars().filter(|c| set.contains(c)).count();
    n(&['「']) > n(&['」']) || n(&['『']) > n(&['』']) || n(&['（', '(']) > n(&['）', ')'])
}

/// A numbered / lettered choice (1夢の…, A:…, ①…): two of them in a row are
/// list items, never one paragraph.
fn is_list_item(s: &str) -> bool {
    let mut it = s.chars();
    let marker = it.next().is_some_and(|m| {
        m.is_ascii_digit()
            || ('０'..='９').contains(&m)
            || ('A'..='H').contains(&m)
            || ('Ａ'..='Ｈ').contains(&m)
            || ('①'..='⑳').contains(&m)
            || ('❶'..='❿').contains(&m)
            || m == '⓪'
    });
    let mut c = it.next();
    if c.is_some_and(|c| matches!(c, ':' | '：' | '.' | '．' | ')' | '）')) {
        c = it.next();
    }
    marker
        && c.is_some_and(|c| ('\u{3040}'..='\u{30FF}').contains(&c) || ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

/// True when `next` starts right under the character after `prev`'s
/// `name「` (the hanging indent of `name「…` dialogue).
fn hangs_under_name(prev: &OcrBox, next: &OcrBox) -> bool {
    let chars = prev.text.chars().count().max(1);
    let Some(k) = prev.text.chars().position(|c| c == '「') else {
        return false;
    };
    if !(1..=8).contains(&k) {
        return false;
    }
    let cw = prev.w as f32 / chars as f32;
    (next.x as f32 - (prev.x as f32 + (k + 1) as f32 * cw)).abs() <= cw
}

/// True when `next` continues the paragraph whose text so far is `para` and
/// whose last line is `prev`: the next row down for horizontal text, the
/// next column to the left for tategaki. Never across orientations.
fn continues_paragraph(prev: &OcrBox, next: &OcrBox, para: &str) -> bool {
    match (is_vertical(prev), is_vertical(next)) {
        (false, false) => continues_line(prev, next, false, para),
        (true, true) => continues_line(&transposed(prev), &transposed(next), true, para),
        _ => false,
    }
}

/// A tategaki column as the equivalent horizontal line: the reading axis
/// becomes x and columns further left become rows further down.
fn transposed(b: &OcrBox) -> OcrBox {
    // Far right of any screen, yet exact in the f32 math of continues_line.
    const ORIGIN: u32 = 1 << 20;
    OcrBox {
        x: b.y,
        y: ORIGIN.saturating_sub(b.x + b.w),
        w: b.h,
        h: b.w,
        text: b.text.clone(),
        confidence: b.confidence,
    }
}

/// The Japanese utterance boundaries between `prev` and `next` allow a
/// merge.
fn japanese_continues(prev: &OcrBox, next: &OcrBox, columns: bool) -> bool {
    // Utterance boundaries: list items, an opening quote / `name「`, a
    // closing quote.
    if is_list_item(&prev.text) && is_list_item(&next.text) {
        return false;
    }
    if starts_paragraph(&next.text) || (ends_quote(&prev.text) && !continues_quote(&next.text)) {
        return false;
    }
    // A name plate / menu label never starts a paragraph. A short `next`
    // is only the tail of a wrapped sentence that hasn't ended; for
    // horizontal text also under a much wider line (big vertical fonts make
    // every column short-ish) unless the tail itself ends the sentence.
    if is_nameplate_like(prev) {
        return false;
    }
    !(is_nameplate_like(next)
        && (ends_sentence(&prev.text)
            || (!columns && prev.w < 4 * next.w && !ends_sentence(&next.text))))
}

// A Latin line of at most LATIN_NAMEPLATE_CHARS characters in at most
// LATIN_NAMEPLATE_WORDS words, each capitalized (or not a letter), with no
// comma and no sentence punctuation at its end reads as a name plate
// ("Masao Ayukawa", "ZAGREUS", "- The White-Haired Girl -"). Above a line
// at least LATIN_NAMEPLATE_WIDER times its width it's the speaker's.
const LATIN_NAMEPLATE_CHARS: usize = 24;
const LATIN_NAMEPLATE_WORDS: usize = 4;
const LATIN_NAMEPLATE_WIDER: f32 = 1.5;
const LATIN_MIN_HEIGHT_RATIO: f32 = 0.45;

fn is_latin_nameplate(b: &OcrBox) -> bool {
    let t = b.text.trim();
    let words: Vec<&str> = t.split_whitespace().collect();
    !words.is_empty()
        && t.chars().count() <= LATIN_NAMEPLATE_CHARS
        && words.len() <= LATIN_NAMEPLATE_WORDS
        && !t.contains([',', ';'])
        && !latin_ends_sentence(t)
        && !t.ends_with(':')
        && words.iter().all(|w| !w.starts_with(char::is_lowercase))
}

/// Sentence-final punctuation (. ! ? …), possibly inside closing quotes /
/// brackets.
fn latin_ends_sentence(s: &str) -> bool {
    s.trim_end()
        .trim_end_matches(['"', '”', '’', '\'', ')', ']', '»'])
        .ends_with(['.', '!', '?', '…', '。', '！', '？'])
}

/// A numbered / lettered choice: "1. …", "2) …", "A. …".
fn is_latin_list_item(s: &str) -> bool {
    let t = s.trim_start();
    let marker = t
        .find(['.', ')'])
        .filter(|&k| (1..=2).contains(&k))
        .filter(|&k| t[..k].chars().all(|c| c.is_ascii_digit()) || (k == 1 && t.starts_with(|c: char| ('A'..='H').contains(&c))));
    marker.is_some_and(|k| t[k + 1..].starts_with(' '))
}

/// A Latin line that opens an utterance: an opening quote (also after a
/// dialogue dash: `- "…`), a `Name:` prefix ("Stella: …", "KING KNIGHT:
/// …") or a `SPEAKER –` prefix in capitals, optionally with a [tag] ("YOU –
/// …", "INLAND EMPIRE [Easy: Success] - …").
fn starts_latin_utterance(s: &str) -> bool {
    let t = s.trim_start();
    let quote = ['"', '“', '‘', '「', '『'];
    if t.starts_with(quote) || t.trim_start_matches(['-', '–', '—']).strip_prefix(' ').is_some_and(|r| r.starts_with(quote)) {
        return true;
    }
    let name_char = |c: char| c.is_alphabetic() || matches!(c, ' ' | '\'' | '’' | '.' | '-');
    // `Name:` — one to three capitalized words, then a colon and a space.
    if let Some(k) = t.find(':')
        && k <= LATIN_NAMEPLATE_CHARS
        && t[..k].chars().all(name_char)
        && (1..=3).contains(&t[..k].split_whitespace().count())
        && t[..k].split_whitespace().all(|w| w.starts_with(char::is_uppercase))
        && t[k + 1..].starts_with(' ')
    {
        return true;
    }
    // `SPEAKER –` — capitals (at least two letters), an optional [tag],
    // then a dash between spaces.
    let caps: String = t.chars().take_while(|&c| c.is_uppercase() || matches!(c, ' ' | '\'' | '’')).collect();
    let mut rest = &t[caps.len()..];
    if caps.chars().filter(|c| c.is_alphabetic()).count() < 2 || !caps.ends_with(' ') {
        return false;
    }
    if rest.starts_with('[')
        && let Some(end) = rest.find(']')
    {
        rest = rest[end + 1..].trim_start();
    }
    rest.starts_with(['-', '–', '—']) && rest[rest.chars().next().map_or(0, char::len_utf8)..].starts_with(' ')
}

/// An utterance / paragraph boundary between Latin lines `prev` and
/// `next`: a speaker's name plate above a wider line, a name plate after a
/// finished sentence, two list items, a line that opens an utterance, or a
/// closing quote ending `prev` unless `next` carries on in lowercase.
fn latin_breaks(prev: &OcrBox, next: &OcrBox) -> bool {
    if is_latin_nameplate(prev) && next.w as f32 >= LATIN_NAMEPLATE_WIDER * prev.w as f32 {
        return true;
    }
    if is_latin_nameplate(next) && latin_ends_sentence(&prev.text) {
        return true;
    }
    if is_latin_list_item(&prev.text) && is_latin_list_item(&next.text) {
        return true;
    }
    if starts_latin_utterance(&next.text) {
        return true;
    }
    prev.text.trim_end().ends_with(['"', '”']) && !next.text.trim_start().starts_with(char::is_lowercase)
}

/// Append line `next` to paragraph text `acc`: Japanese joins directly;
/// Latin-script lines get one space, except a word hyphenated across the
/// break ("extraordi-" + "nary": the hyphen goes) and a dash ending the
/// line ("enough—" + "just").
fn append_line(acc: &mut String, next: &str) {
    let next = next.trim_start();
    let trimmed = acc.trim_end();
    let (Some(last), Some(first)) = (trimmed.chars().last(), next.chars().next()) else {
        acc.push_str(next);
        return;
    };
    let cjk = |c: char| has_japanese(c.encode_utf8(&mut [0; 4])) || matches!(c as u32, 0x3000..=0x303F | 0xFF00..=0xFFEF);
    if cjk(last) || cjk(first) {
        acc.push_str(next);
        return;
    }
    let before = trimmed.chars().rev().nth(1);
    acc.truncate(trimmed.len());
    if matches!(last, '-' | '\u{2010}' | '\u{00AD}') && before.is_some_and(char::is_alphabetic) && first.is_lowercase() {
        acc.pop();
    } else if !matches!(last, '—' | '–') || before.is_some_and(|c| c == ' ') {
        acc.push(' ');
    }
    acc.push_str(next);
}

/// True when horizontal line `next` reads as the line directly below
/// `prev` in the same paragraph (text so far: `para`). `columns`: the lines
/// are transposed tategaki columns.
fn continues_line(prev: &OcrBox, next: &OcrBox, columns: bool, para: &str) -> bool {
    // English (no Japanese on either side) has its own boundaries.
    let latin = !columns && !has_japanese(para) && !has_japanese(&next.text);
    if latin {
        if latin_breaks(prev, next) {
            return false;
        }
    } else if !japanese_continues(prev, next, columns) {
        return false;
    }
    // Column spacing (and ruby beside the columns) runs wider than line
    // spacing; so does an old engine's spacing inside a quote that hasn't
    // closed yet.
    let max_gap = if columns {
        1.0
    } else if unclosed_quote(para) {
        1.2
    } else {
        0.8
    };
    let (ph, nh) = (prev.h.max(1) as f32, next.h.max(1) as f32);
    let line_h = ph.max(nh);
    // Similar glyph size. A Latin line of x-height letters ("now.") boxes
    // much shorter than one with capitals, descenders and quotes.
    if ph.min(nh) / line_h < if latin { LATIN_MIN_HEIGHT_RATIO } else { 0.7 } {
        return false;
    }
    // `next` must start on a lower row, with a small gap.
    let prev_bottom = (prev.y + prev.h) as f32;
    if (next.y as f32) < prev.y as f32 + 0.5 * line_h {
        return false;
    }
    if next.y as f32 - prev_bottom >= max_gap * line_h {
        return false;
    }
    // Same column: left edges within ~1.5 glyphs (allows the indent under
    // an opening 「, and the deeper one under `name「`), or most of the
    // narrower line overlaps the other.
    let left_close = (next.x as f32 - prev.x as f32).abs() <= 1.5 * line_h
        || (!latin && !is_nameplate_like(next) && hangs_under_name(prev, next));
    // Two centered lines of different length (titles, captions) are not a
    // wrapped paragraph; in English they're as likely a speech bubble.
    let (p_right, n_right) = ((prev.x + prev.w) as f32, (next.x + next.w) as f32);
    let centers = ((2 * prev.x + prev.w) as f32 - (2 * next.x + next.w) as f32).abs() / 2.0;
    if !latin && !left_close && (p_right - n_right).abs() > 1.5 * line_h && centers < line_h {
        return false;
    }
    let lo = prev.x.max(next.x);
    let hi = (prev.x + prev.w).min(next.x + next.w);
    let overlap = hi.saturating_sub(lo) as f32;
    let narrower = prev.w.min(next.w).max(1) as f32;
    left_close || overlap / narrower >= 0.8
}

/// Gap between consecutive lines of a paragraph across the reading
/// direction (negative when they overlap).
fn line_gap(prev: &OcrBox, next: &OcrBox) -> i64 {
    if is_vertical(prev) {
        prev.x as i64 - (next.x + next.w) as i64
    } else {
        next.y as i64 - (prev.y + prev.h) as i64
    }
}

/// True when another Japanese line of the same orientation sits on
/// `boxes[k]`'s row less than two line heights before or after it: `k` is
/// one cell of a grid (two-column menu), whose columns aren't paragraphs.
fn in_grid(boxes: &[OcrBox], k: usize) -> bool {
    let vertical = is_vertical(&boxes[k]);
    let line = |b: &OcrBox| if vertical { transposed(b) } else { b.clone() };
    let b = line(&boxes[k]);
    boxes.iter().enumerate().any(|(j, o)| {
        if j == k || is_vertical(o) != vertical || !has_japanese(&o.text) {
            return false;
        }
        let o = line(o);
        let line_h = b.h.max(o.h) as f32;
        let centers = ((2 * o.y + o.h) as f32 - (2 * b.y + b.h) as f32).abs();
        let gap = (o.x as f32 - (b.x + b.w) as f32).max(b.x as f32 - (o.x + o.w) as f32);
        centers <= b.h.min(o.h) as f32 && gap >= -0.25 * line_h && gap < 2.0 * line_h
    })
}

fn union(a: &OcrBox, b: &OcrBox) -> (u32, u32, u32, u32) {
    let x1 = a.x.min(b.x);
    let y1 = a.y.min(b.y);
    let x2 = (a.x + a.w).max(b.x + b.w);
    let y2 = (a.y + a.h).max(b.y + b.h);
    (x1, y1, x2, y2)
}

/// True when rect (x1, y1, x2, y2) covers more than a fifth of `b`, not
/// counting the outer quarters of `b` across its line (detector padding
/// that overlaps the neighbouring rows).
fn covers(r: (u32, u32, u32, u32), b: &OcrBox) -> bool {
    let (mut x1, mut y1, mut x2, mut y2) = (b.x, b.y, b.x + b.w, b.y + b.h);
    if is_vertical_rect(b.w, b.h) {
        x1 += b.w / 4;
        x2 -= b.w / 4;
    } else {
        y1 += b.h / 4;
        y2 -= b.h / 4;
    }
    let w = r.2.min(x2).saturating_sub(r.0.max(x1));
    let h = r.3.min(y2).saturating_sub(r.1.max(y1));
    (w as u64 * h as u64) * 5 > (x2 - x1) as u64 * (y2 - y1) as u64
}

/// Merge the lines of each paragraph (e.g. a wrapped 2–3 line VN dialogue
/// box, or adjacent tategaki columns, read right to left) into a single box
/// so the translator sees the whole sentence. Union rect, text concatenated
/// (Japanese without separator, English with a space: see append_line),
/// min confidence; paragraphs come out in the reading order of their first
/// lines. A line joins the nearest open paragraph it continues, also across
/// boxes in between in reading order (side buttons on the same rows, a
/// parallel text panel) but not across a grid of menu cells. A merge that
/// would make the box cover another box (e.g. when the detector split the
/// first row in two) is skipped, so translations never stack.
pub fn merge_adjacent_lines(boxes: Vec<OcrBox>) -> Vec<OcrBox> {
    struct Paragraph {
        acc: OcrBox,
        last: usize,
        members: Vec<usize>,
    }
    let mut paras: Vec<Paragraph> = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        // (gap, paragraph, union rect); ties go to the latest paragraph.
        let mut best: Option<(i64, usize, (u32, u32, u32, u32))> = None;
        for (pi, p) in paras.iter().enumerate().rev() {
            let last = &boxes[p.last];
            if !continues_paragraph(last, b, &p.acc.text) {
                continue;
            }
            if p.last + 1 != i && (in_grid(&boxes, p.last) || in_grid(&boxes, i)) {
                continue;
            }
            let r = union(&p.acc, b);
            let clashes = boxes
                .iter()
                .enumerate()
                .any(|(j, o)| j != i && !p.members.contains(&j) && covers(r, o));
            if clashes {
                continue;
            }
            let gap = line_gap(last, b);
            if best.is_none_or(|(g, ..)| gap < g) {
                best = Some((gap, pi, r));
            }
        }
        match best {
            Some((_, pi, (x1, y1, x2, y2))) => {
                let p = &mut paras[pi];
                p.acc.x = x1;
                p.acc.y = y1;
                p.acc.w = x2 - x1;
                p.acc.h = y2 - y1;
                append_line(&mut p.acc.text, &b.text);
                p.acc.confidence = p.acc.confidence.min(b.confidence);
                p.last = i;
                p.members.push(i);
            }
            None => paras.push(Paragraph {
                acc: b.clone(),
                last: i,
                members: vec![i],
            }),
        }
    }
    paras.into_iter().map(|p| p.acc).collect()
}

/// Drop ruby (furigana): a small kana-only (or non-Japanese, i.e. misread)
/// horizontal box under 0.6× the height of a line it sits directly above,
/// within that line's horizontal extent. Ruby otherwise comes out as junk
/// boxes that also split paragraphs.
pub fn drop_ruby(boxes: Vec<OcrBox>) -> Vec<OcrBox> {
    let ruby: Vec<bool> = boxes
        .iter()
        .map(|b| {
            let t = b.text.trim();
            let kana = !t.is_empty() && t.chars().all(is_kana);
            !is_vertical_rect(b.w, b.h)
                && (kana || !has_japanese(t))
                && boxes.iter().any(|o| {
                    let (oh, gap) = (o.h as f32, o.y as f32 - (b.y + b.h) as f32);
                    !std::ptr::eq(o, b)
                        && !is_vertical_rect(o.w, o.h)
                        && 10 * b.h < 6 * o.h
                        && b.y < o.y
                        && gap >= -0.3 * oh
                        && gap < 0.25 * oh
                        && b.x as f32 + 0.5 * oh >= o.x as f32
                        && (b.x + b.w) as f32 <= (o.x + o.w) as f32 + 0.5 * oh
                })
        })
        .collect();
    boxes
        .into_iter()
        .zip(ruby)
        .filter_map(|(b, r)| (!r).then_some(b))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(x: u32, y: u32, w: u32, h: u32, text: &str, confidence: f32) -> OcrBox {
        OcrBox {
            x,
            y,
            w,
            h,
            text: text.to_string(),
            confidence,
        }
    }

    fn texts(boxes: &[OcrBox]) -> Vec<&str> {
        boxes.iter().map(|b| b.text.as_str()).collect()
    }

    #[test]
    fn japanese_detection() {
        assert!(has_japanese("こんにちは"));
        assert!(has_japanese("カタカナ"));
        assert!(has_japanese("漢字"));
        assert!(has_japanese("ｶﾀｶﾅ"));
        assert!(has_japanese("Hello 世界"));
        assert!(!has_japanese("Hello, world"));
        assert!(!has_japanese("・ Item one ・ Item two"));
        assert!(!has_japanese("ー･ｰ"));
        assert!(!has_japanese(""));
    }

    #[test]
    fn source_text_per_language() {
        assert!(has_source_text("Hello there", "en"));
        assert!(has_source_text("Où est-il ?", "en"));
        assert!(has_source_text("HP 120/120", "en"));
        assert!(!has_source_text("120/120", "en"));
        assert!(!has_source_text("* A !!", "en"));
        assert!(!has_source_text("♪ … ▼", "en"));
        assert!(!has_source_text("こんにちは", "en"));
        assert!(has_source_text("こんにちは", "ja"));
        assert!(!has_source_text("Hello", "ja"));
        // An unresolved "auto" reads as Japanese.
        assert!(has_source_text("こんにちは", "auto"));
    }

    #[test]
    fn merges_wrapped_english_lines_with_a_space() {
        let boxes = vec![
            bx(52, 600, 1180, 40, "Her long hair, reaching halfway down her back, was gently", 0.9),
            bx(52, 645, 400, 36, "fluttering behind her.", 0.8),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(
            texts(&out),
            vec!["Her long hair, reaching halfway down her back, was gently fluttering behind her."]
        );
        assert_eq!((out[0].x, out[0].y, out[0].w, out[0].h, out[0].confidence), (52, 600, 1180, 81, 0.8));
        // A short x-height tail ("now.") boxes much lower than its line.
        let boxes = vec![
            bx(51, 27, 909, 55, "\"Y...Yeah, thanks, Rika-chan. The pain's going away", 0.9),
            bx(54, 87, 84, 28, "now.\"", 0.9),
        ];
        assert_eq!(
            texts(&merge_adjacent_lines(boxes)),
            vec!["\"Y...Yeah, thanks, Rika-chan. The pain's going away now.\""]
        );
    }

    #[test]
    fn joins_hyphenated_and_dashed_english_breaks() {
        let pair = |a: &str, b: &str| {
            let boxes = vec![bx(100, 400, 900, 36, a, 0.9), bx(100, 440, 600, 36, b, 0.9)];
            merge_adjacent_lines(boxes).remove(0).text
        };
        assert_eq!(pair("It was an extraordi-", "nary day, wasn't it?"), "It was an extraordinary day, wasn't it?");
        assert_eq!(pair("You'll find Heliodor easily enough—", "just head north."), "You'll find Heliodor easily enough—just head north.");
        assert_eq!(pair("INLAND EMPIRE [Easy: Success] -", "Good, these people know"), "INLAND EMPIRE [Easy: Success] - Good, these people know");
        assert_eq!(pair("I'd like to call this self-", "Defense Day."), "I'd like to call this self- Defense Day.");
    }

    #[test]
    fn keeps_english_name_plates_apart() {
        // Speaker above the dialogue.
        let boxes = vec![
            bx(370, 640, 250, 30, "Masao Ayukawa", 0.9),
            bx(372, 676, 490, 32, "And feast your eyes upon New", 0.9),
            bx(372, 712, 520, 32, "Dam City's finest fish... heads.", 0.9),
        ];
        assert_eq!(
            texts(&merge_adjacent_lines(boxes)),
            vec!["Masao Ayukawa", "And feast your eyes upon New Dam City's finest fish... heads."]
        );
        // Speaker below a finished sentence.
        let boxes = vec![
            bx(355, 1015, 720, 40, "You scared me, sneaking into my", 0.9),
            bx(355, 1060, 330, 40, "room like that!", 0.9),
            bx(380, 1105, 160, 40, "Abigail", 0.9),
        ];
        assert_eq!(
            texts(&merge_adjacent_lines(boxes)),
            vec!["You scared me, sneaking into my room like that!", "Abigail"]
        );
    }

    #[test]
    fn splits_english_utterances() {
        // A line opening with a quote, after a closing quote.
        let boxes = vec![
            bx(51, 27, 909, 55, "\"Y...Yeah, thanks, Rika-chan. The pain's going away", 0.9),
            bx(54, 87, 84, 28, "now.\"", 0.9),
            bx(55, 118, 650, 45, "\"Yay~! ...Rika-chan! Good mor~ning!\"", 0.9),
            bx(55, 165, 540, 42, "\"...Good morning to you, Rena.", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 3);
        // `Name:` and `SPEAKER –` prefixes.
        let boxes = vec![
            bx(44, 558, 674, 33, "Dorothy: They would put my mind on a", 0.9),
            bx(44, 593, 628, 35, "vacuum cleaner for three years and then", 0.9),
            bx(44, 628, 674, 33, "Stella: Yeah, yeah. Stare at the cat-eared", 0.9),
        ];
        assert_eq!(
            texts(&merge_adjacent_lines(boxes)),
            vec![
                "Dorothy: They would put my mind on a vacuum cleaner for three years and then",
                "Stella: Yeah, yeah. Stare at the cat-eared"
            ]
        );
        let boxes = vec![
            bx(1259, 357, 388, 24, "YOU – \"Not too hot. I'm on a 50-year losing", 0.9),
            bx(1259, 381, 388, 24, "streak, you know?", 0.9),
            bx(1257, 405, 478, 24, "IDIOT DOOM SPIRAL – \"That's harsh. I'm like three or maybe", 0.9),
            bx(1257, 429, 470, 24, "SUGGESTION [Easy: Success] – This guy's your buddy-buddy.", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 3);
    }

    #[test]
    fn merges_all_caps_bubble_lines_and_keeps_choices_apart() {
        // Centered speech bubble lines.
        let boxes = vec![
            bx(600, 400, 440, 60, "COME ON, LET'S GO STEAL", 0.9),
            bx(640, 465, 360, 60, "FROM MY BOSS, WHO", 0.9),
            bx(700, 530, 220, 60, "TRUSTED ME.", 0.9),
        ];
        assert_eq!(
            texts(&merge_adjacent_lines(boxes)),
            vec!["COME ON, LET'S GO STEAL FROM MY BOSS, WHO TRUSTED ME."]
        );
        let boxes = vec![bx(810, 450, 150, 30, "DIDN'T YOU HEAR", 0.9), bx(840, 485, 90, 30, "ME CALL?", 0.9)];
        assert_eq!(texts(&merge_adjacent_lines(boxes)), vec!["DIDN'T YOU HEAR ME CALL?"]);
        let boxes = vec![
            bx(1268, 677, 380, 24, "1. - \"What do you guys do around here?\"", 0.9),
            bx(1268, 701, 404, 24, "2. - \"What is a... Tequila Sunset? You keep saying it.\"", 0.9),
            bx(1268, 725, 250, 24, "3) Leave.", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 3);
        assert!(starts_latin_utterance("- \"Be seein' you.\" [Leave.]"));
        assert!(!starts_latin_utterance("- not a quote"));
        assert!(is_latin_list_item("A. Ask about the night"));
        assert!(!is_latin_list_item("I...break down?"));
        assert!(!is_latin_list_item("A watch...? Hmm"));
    }

    #[test]
    fn merges_wrapped_dialogue_lines() {
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気ですね。", 0.9),
            bx(130, 438, 300, 30, "散歩に行きましょう。", 0.8),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].text,
            "今日はとても良い天気ですね。散歩に行きましょう。"
        );
        assert_eq!(
            (out[0].x, out[0].y, out[0].w, out[0].h),
            (100, 400, 600, 68)
        );
        assert_eq!(out[0].confidence, 0.8);
    }

    #[test]
    fn keeps_name_plate_separate() {
        let boxes = vec![
            bx(100, 360, 60, 30, "葵", 0.95),
            bx(100, 400, 600, 30, "今日はとても良い天気ですね。", 0.9),
            bx(100, 438, 600, 30, "散歩に行きましょうか、先輩。", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "葵");
        assert_eq!(
            out[1].text,
            "今日はとても良い天気ですね。散歩に行きましょうか、先輩。"
        );
    }

    #[test]
    fn keeps_menu_labels_and_distant_lines_separate() {
        let menu = vec![
            bx(500, 200, 100, 30, "はじめから", 0.9),
            bx(500, 240, 100, 30, "つづきから", 0.9),
            bx(500, 280, 60, 30, "設定", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(menu).len(), 3);
        let far = vec![
            bx(100, 100, 600, 30, "一行目のとても長いテキストです。", 0.9),
            bx(100, 200, 600, 30, "離れた別の段落のテキストです。", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(far).len(), 2);
        let same_row = vec![
            bx(100, 100, 400, 30, "左側にある長いテキストです。", 0.9),
            bx(600, 102, 400, 30, "右側にある長いテキストです。", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(same_row).len(), 2);
    }

    #[test]
    fn merges_short_tail_of_wrapped_sentence() {
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気だと思いま", 0.9),
            bx(100, 438, 112, 30, "すね。", 0.8),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "今日はとても良い天気だと思いますね。");
        // After a finished sentence, a short line stays on its own.
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気ですね。", 0.9),
            bx(100, 438, 112, 30, "はい。", 0.8),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
    }

    #[test]
    fn keeps_hidpi_name_plate_separate() {
        let boxes = vec![
            bx(100, 340, 200, 40, "ナレーター", 0.9),
            bx(100, 392, 1200, 40, "今日はとても良い天気ですね。", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "ナレーター");
    }

    #[test]
    fn does_not_merge_over_a_split_row() {
        // The detector split row 1; merging row 2 into its right half would
        // grow that box over the left half.
        let boxes = vec![
            bx(100, 400, 300, 30, "今日はとても", 0.9),
            bx(420, 400, 280, 30, "良い天気ですね、先輩", 0.9),
            bx(100, 438, 600, 30, "散歩に行きましょうか、先輩。", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 3);
        assert_eq!((out[1].x, out[1].w), (420, 280));
    }

    #[test]
    fn opening_quote_or_name_quote_starts_a_paragraph() {
        // Without the quote rule these two would merge (aligned, close, the
        // first line hasn't ended).
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気だと思いますが", 0.9),
            bx(100, 438, 600, 30, "「散歩に行きましょうか、先輩」", 0.9),
            bx(100, 476, 600, 30, "葵「散歩に行きましょうか、先輩", 0.9),
            bx(100, 514, 600, 30, "美樹：「散歩に行きましょうか、先輩", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 4);
        assert!(starts_paragraph("『題名』"));
        assert!(starts_paragraph("（心の声"));
        assert!(!starts_paragraph("ゲンさん「なんだね"));
        assert!(!starts_paragraph("一二三四五六七「長すぎる名前"));
        assert!(!starts_paragraph("あの「に"));
    }

    #[test]
    fn closing_quote_ends_a_paragraph_unless_continued() {
        let boxes = vec![
            bx(100, 400, 600, 30, "「今日はとても良い天気ですね」", 0.9),
            bx(100, 438, 600, 30, "散歩に行こうかと思ったけれど、やめた。", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
        let boxes = vec![
            bx(100, 400, 600, 30, "「今日はとても良い天気ですね」", 0.9),
            bx(100, 438, 600, 30, "と彼女は言った。散歩日和だった。", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 1);
    }

    #[test]
    fn merges_across_side_buttons_in_reading_order() {
        // A "Next" button on the second row sits between the two lines in
        // reading order.
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気ですね、先輩。散歩に", 0.9),
            bx(900, 440, 60, 20, "Next", 0.9),
            bx(100, 438, 500, 30, "行きましょうか、先輩。", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(
            texts(&out),
            vec!["今日はとても良い天気ですね、先輩。散歩に行きましょうか、先輩。", "Next"]
        );
        // Two side-by-side panels whose rows interleave.
        let boxes = vec![
            bx(130, 288, 170, 19, "「やはり、エレベーター", 0.9),
            bx(430, 288, 170, 19, "「そうか……コクピッ", 0.9),
            bx(126, 309, 177, 18, "では下の階には行けない", 0.9),
            bx(425, 308, 173, 19, "トにも下の情報は入って", 0.9),
            bx(127, 329, 73, 17, "ようです」", 0.9),
            bx(423, 329, 56, 17, "こない」", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(
            texts(&out),
            vec![
                "「やはり、エレベーターでは下の階には行けないようです」",
                "「そうか……コクピットにも下の情報は入ってこない」"
            ]
        );
    }

    #[test]
    fn open_quote_allows_wider_line_spacing() {
        // Gap of one line height: too wide for plain lines, fine inside an
        // open quote.
        let boxes = vec![
            bx(100, 400, 600, 30, "「今日はとても良い天気ですね、先輩", 0.9),
            bx(100, 460, 600, 30, "散歩に行きましょうか、先輩」", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 1);
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気ですね、先輩", 0.9),
            bx(100, 460, 600, 30, "散歩に行きましょうか、先輩", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
    }

    #[test]
    fn merges_short_tail_that_ends_the_sentence() {
        // The tail is short but more than a quarter of the first line.
        let boxes = vec![
            bx(100, 400, 300, 30, "今日はとても良い天気だと", 0.9),
            bx(100, 438, 112, 30, "思うよ。", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(texts(&out), vec!["今日はとても良い天気だと思うよ。"]);
        // Not when the short line doesn't end the sentence either.
        let boxes = vec![
            bx(100, 400, 300, 30, "今日はとても良い天気だと", 0.9),
            bx(100, 438, 112, 30, "思うけど", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
    }

    #[test]
    fn keeps_list_items_apart() {
        let boxes = vec![
            bx(78, 272, 400, 29, "1夢のこととか、よくここで話したね", 0.9),
            bx(78, 300, 400, 28, "2ビックリしたよ、あんな所で会うなんて", 0.9),
            bx(78, 329, 400, 26, "3:カウンターもピンボールも、あの頃のまま", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 3);
        assert!(is_list_item("A:サラについてきく"));
        assert!(is_list_item("①はい"));
        assert!(!is_list_item("8620形、通称"));
        assert!(!is_list_item("AUTO"));
    }

    #[test]
    fn hanging_indent_under_name_quote_is_aligned() {
        // The second line starts under the character after 「 and runs
        // further right than the first.
        let boxes = vec![
            bx(100, 400, 400, 30, "ゲンさん「なんだね、あんた達は?", 0.9),
            bx(241, 438, 500, 30, "お客じゃないなら、さっさと帰ってくんな!」", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].x, out[0].w), (100, 641));
    }

    #[test]
    fn keeps_centered_lines_apart() {
        let boxes = vec![
            bx(100, 400, 800, 30, "とても長い一行目のテキストがここにあります", 0.9),
            bx(300, 438, 400, 30, "二行目は中央に寄せてある", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
    }

    #[test]
    fn covers_check_ignores_detector_padding() {
        // A label whose padded box reaches 10 px up into the second line.
        let boxes = vec![
            bx(100, 400, 600, 30, "今日はとても良い天気ですね、先輩。散歩に", 0.9),
            bx(100, 438, 600, 30, "行きましょうか、先輩。", 0.9),
            bx(550, 458, 100, 40, "設定", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 2);
        assert_eq!(out[1].text, "設定");
    }

    #[test]
    fn keeps_menu_grid_columns_apart() {
        // Two-column menu: cells of the same column must not chain up.
        let boxes = vec![
            bx(14, 18, 123, 25, "夜の行動について聞く", 0.9),
            bx(166, 18, 128, 24, "サラの自殺の原因を聞く", 0.9),
            bx(16, 40, 144, 25, "サラの母親について聞く", 0.9),
            bx(171, 39, 141, 25, "生命保険について聞く", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 4);
    }

    #[test]
    fn drops_ruby_above_lines() {
        let boxes = vec![
            bx(1124, 183, 33, 9, "ハチロ", 0.9),
            bx(581, 187, 572, 24, "「旧帝鉄が誇る、国産量産第一号の蒸気機関車", 0.9),
            bx(605, 925, 38, 12, "A*", 0.6),
            bx(696, 925, 35, 14, "なか", 0.9),
            bx(549, 940, 564, 37, "お部屋の中にしいてちょうだい!", 0.9),
            // A small kanji label and a far-away kana label stay.
            bx(100, 486, 40, 12, "注釈", 0.9),
            bx(100, 300, 60, 12, "ひらがな", 0.9),
            bx(90, 500, 400, 30, "本文のテキストです。", 0.9),
        ];
        let out = drop_ruby(boxes);
        assert_eq!(
            texts(&out),
            vec![
                "「旧帝鉄が誇る、国産量産第一号の蒸気機関車",
                "お部屋の中にしいてちょうだい!",
                "注釈",
                "ひらがな",
                "本文のテキストです。"
            ]
        );
    }

    #[test]
    fn vertical_needs_tall_box_and_two_chars() {
        assert!(is_vertical(&bx(0, 0, 30, 200, "縦書き", 0.9)));
        assert!(is_vertical(&bx(0, 0, 30, 45, "警告", 0.9)));
        assert!(!is_vertical(&bx(0, 0, 10, 30, "!", 0.9)));
        assert!(!is_vertical(&bx(0, 0, 30, 40, "縦書き", 0.9)));
        assert!(!is_vertical(&bx(0, 0, 300, 30, "横書きです", 0.9)));
    }

    #[test]
    fn merges_tategaki_columns_right_to_left() {
        let boxes = vec![
            bx(1000, 120, 30, 300, "今日はとても良い天気ですね、", 0.9),
            bx(955, 120, 30, 280, "散歩に行きましょうかと思いま", 0.8),
            bx(910, 150, 30, 60, "した。", 0.95),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].text,
            "今日はとても良い天気ですね、散歩に行きましょうかと思いました。"
        );
        assert_eq!(
            (out[0].x, out[0].y, out[0].w, out[0].h),
            (910, 120, 120, 300)
        );
        assert_eq!(out[0].confidence, 0.8);
        // A shortish last column (big font) still joins an unfinished
        // sentence; a short column after a finished one doesn't.
        let boxes = vec![
            bx(1522, 183, 41, 415, "せっかくだし、一緒に", 0.9),
            bx(1453, 178, 41, 230, "帰ろうか？」", 0.9),
            bx(1384, 178, 41, 200, "うん。", 0.9),
        ];
        let out = merge_adjacent_lines(boxes);
        assert_eq!(texts(&out), vec!["せっかくだし、一緒に帰ろうか？」", "うん。"]);
    }

    #[test]
    fn keeps_columns_apart_from_rows_and_distant_columns() {
        // Horizontal name plate line above a column: different orientation.
        let boxes = vec![
            bx(800, 80, 260, 30, "とても長い横書きのテキスト", 0.9),
            bx(1000, 120, 30, 300, "今日はとても良い天気ですね", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
        // Two columns three column-widths apart.
        let boxes = vec![
            bx(1000, 120, 30, 300, "今日はとても良い天気ですね", 0.9),
            bx(880, 120, 30, 300, "離れた別の段落のテキスト", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
        // Short vertical menu items stay apart.
        let boxes = vec![
            bx(700, 100, 30, 150, "はじめから", 0.9),
            bx(650, 100, 30, 150, "つづきから", 0.9),
        ];
        assert_eq!(merge_adjacent_lines(boxes).len(), 2);
    }
}
