//! Who's speaking, for the dub cast: one stable identity per character
//! across name changes and OCR noise, and the evidence for their gender.
//!
//! Characters are keyed by their name plate's source text
//! (`cast::plate_key`). A plate not seen before is checked against the
//! characters already met: did one of them introduce themself under this
//! name (俺は【セブン】でいこう, "call me Seven") earlier this session?
//! Optionally (`same_llm`, `look_same`; off by default — both were
//! unreliable on test footage, see their docs): does the local LLM, given
//! the recent dialogue, think it's someone listed? Does the decision model
//! see the same person on screen? Only strong combined evidence makes the
//! new name an alias of a known character; otherwise it's a new one.
//! "???"-type plates are never cast: each such line is checked the same
//! way and falls back to the narrator.
//!
//! Gender is accumulated per character as log-odds (male +, female −)
//! from Japanese speech cues in their own lines (first person, sentence
//! endings), how others address them (〜くん, 〜ちゃん), name semantics
//! (〜子, 〜郎, 姫, 翁…), English cues (Mr./Ms., he/she in narration), the
//! LLM's trait guesses and the decision model's look at several frames.
//! The cast entry gets the verdict and its confidence; `cast::settle`
//! decides whether the voice may change.
//!
//! Everything here is memory only (evidence, recent lines, reference
//! frames); the caller writes the cast file, and only while dubbing is on.
//! Nothing is logged; `Outcome::evidence` (names and scores) is for the
//! offline harness.

use crate::cast::{self, CastFile, Found, Recast, Traits, Verdict};
use crate::decide;
use crate::dub::VoiceInfo;
use image::RgbaImage;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use unicode_normalization_alignments::UnicodeNormalization;

/// One line on screen as the engine sees it. Memory only; never logged.
pub struct Line<'a> {
    /// The name plate as shown (source text). None: narration, no plate.
    pub plate: Option<&'a str>,
    /// The speaker's name as displayed (the plate's romanization).
    pub display: Option<&'a str>,
    /// The dialogue in the game's language.
    pub source: &'a str,
    /// Its English (the same text in English games).
    pub english: &'a str,
}

/// What the engine may ask; all local, each may be unavailable.
pub trait Oracles: Sync {
    /// The local LLM (`Translator::complete`).
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Option<String>;
    /// The decision model, loaded with vision.
    fn decider(&self) -> Option<Arc<decide::Decider>>;
    /// The whole game screen at this line (≤ ~640×360), the same one on
    /// every call for a line.
    fn frame(&self) -> Option<Arc<RgbaImage>>;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    /// No plate.
    #[default]
    Narration,
    /// A "???"-type plate (`Outcome::key`: the known character it was
    /// judged to be, if any).
    Hidden,
    /// A known character (by plate key, alias, old romanized key or OCR
    /// misreading).
    Known(Found),
    /// A new name judged to be a known character: now its alias.
    Renamed,
    /// A new character.
    New,
    /// A new name while automatic casting is off: not recorded.
    Uncast,
}

impl Kind {
    /// For logs: no names.
    pub fn label(self) -> &'static str {
        match self {
            Kind::Narration => "narration",
            Kind::Hidden => "hidden speaker",
            Kind::Known(Found::Key) => "known",
            Kind::Known(Found::Alias) => "known by another name",
            Kind::Known(Found::Legacy) => "known (old cast key)",
            Kind::Known(Found::Misread) => "known (OCR misreading)",
            Kind::Renamed => "renamed",
            Kind::New => "new character",
            Kind::Uncast => "not cast",
        }
    }
}

#[derive(Debug, Default)]
pub struct Outcome {
    /// Cast key whose voice speaks the line; None: the narrator.
    pub key: Option<String>,
    pub kind: Kind,
    /// Worth saving now: a new character or alias, a voice (re)pick.
    pub structural: bool,
    /// Anything changed (line counters, gender).
    pub changed: bool,
    pub recast: Option<Recast>,
    /// The speaker's gender as of this line.
    pub verdict: Option<Verdict>,
    /// Names and scores behind the decision, for `translate test-cast`.
    /// Game text: never log it.
    pub evidence: String,
}

// ------------------------------------------------------------------ tuning

/// Lines remembered for context and rename candidates.
const RECENT: usize = 24;
/// A character who spoke within this many lines may be the one renamed.
const CANDIDATE_LINES: u64 = 200;
const MAX_CANDIDATES: usize = 8;
/// Recent lines given to the LLM's same-person question.
const PROMPT_LINES: usize = 8;
const PROMPT_SOURCE_CHARS: usize = 48;
const PROMPT_ENGLISH_CHARS: usize = 110;
const SAME_MAX_TOKENS: usize = 40;
const TRAITS_MAX_TOKENS: usize = 48;
/// Self-introduced names remembered per session.
const INTROS_MAX: usize = 64;
/// A character's own lines kept for the traits prompt.
const OWN_LINES: usize = 8;

/// Rename evidence, as log-odds that a new plate is a given character.
/// Most new names are new people.
const RENAME_PRIOR: f32 = -2.0;
/// A "???" plate is more often someone already on stage.
const HIDDEN_PRIOR: f32 = -1.5;
/// They introduced themself under this name this session.
const INTRO: f32 = 4.5;
/// The LLM picked them: × (2·confidence − 1). On its own it can't reach
/// MERGE_AT from RENAME_PRIOR: a rename needs more than its word.
const LLM_PICK: f32 = 2.5;
/// The LLM said nobody listed (× confidence, for every candidate).
const LLM_NONE: f32 = -1.0;
/// The decision model's same-person look: × logit(p), capped. Faces on
/// screen are often not the speaker's, so it's a minor voice.
const LOOK_SAME: f32 = 0.6;
const LOOK_SAME_CAP: f32 = 1.5;
/// Merge only at or above this score, this far ahead of the runner-up.
const MERGE_AT: f32 = 1.0;
const MERGE_MARGIN: f32 = 1.0;

/// Gender: a verdict needs |log-odds| ≥ this (p ≈ 0.70).
const GENDER_AT: f32 = 0.85;
/// One LLM trait vote (±1, averaged) is worth this much.
const LLM_GENDER: f32 = 1.0;
/// Decision-model looks per character and session.
const LOOKS_MAX: usize = 6;
/// Trait inferences per character and session; retried this many lines
/// apart while the verdict isn't confident.
const TRAIT_TRIES: u32 = 3;
const TRAIT_RETRY_LINES: u64 = 3;
/// A verdict from an earlier session counts at this fraction.
const PRIOR_SCALE: f32 = 0.8;
/// Reference frames kept per character.
const REFS: usize = 2;

// ------------------------------------------------------------------ engine

/// One game's session memory. Create per game; drop it to forget.
#[derive(Default)]
pub struct Engine {
    recent: VecDeque<Seen>,
    chars: HashMap<String, Memory>,
    /// Names characters gave themselves: plate key → (character, line).
    intros: HashMap<String, (String, u64)>,
    line: u64,
    /// Ask the decision model whether a renamed / hidden speaker looks like
    /// a known one (frames are kept for it).
    pub look_same: bool,
    /// Use self-introductions (off: to measure the other evidence alone).
    pub use_intros: bool,
    /// Ask the LLM whether a renamed / hidden speaker is someone listed.
    /// Off by default: on test footage it named a wrong character with
    /// full confidence as often as not, so alone it can't decide anything
    /// (LLM_PICK < MERGE_AT − RENAME_PRIOR) and only adds latency.
    pub same_llm: bool,
    /// Measuring (`translate test-cast --look-all`): every character met is
    /// a candidate and gets the look, not just the few most likely.
    pub look_all: bool,
}

struct Seen {
    /// The character whose line it was (None: narration, unresolved "???").
    key: Option<String>,
    /// The plate as shown ("???" for hidden ones).
    label: Option<String>,
    source: String,
    english: String,
}

#[derive(Default)]
struct Memory {
    ev: Evidence,
    lines: VecDeque<String>,
    refs: Vec<Arc<RgbaImage>>,
    last_line: u64,
    trait_tries: u32,
    trait_line: u64,
    traits: Traits,
    /// Plate keys / display names whose name cues are counted.
    named: HashSet<String>,
    primed: bool,
}

/// Gender evidence for one character: log-odds parts, male positive.
#[derive(Clone, Debug, Default)]
pub struct Evidence {
    prior: f32,
    names: f32,
    speech: f32,
    address: f32,
    english: f32,
    /// LLM votes: +1 male, −1 female.
    llm: Vec<f32>,
    llm_neutral: u32,
    /// Decision model p(male), one per frame.
    looks: Vec<f32>,
}

fn sat(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

fn logit(p: f32) -> f32 {
    let p = p.clamp(0.02, 0.98);
    (p / (1.0 - p)).ln()
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
}

impl Evidence {
    pub fn log_odds(&self) -> f32 {
        let llm = mean(&self.llm) * LLM_GENDER;
        let look = if self.looks.is_empty() {
            0.0
        } else {
            // More frames, more weight: one look can catch the wrong face
            // (a lingering portrait), several rarely all do.
            let w = (0.5 + 0.2 * self.looks.len() as f32).min(1.4);
            w * logit(mean(&self.looks)).clamp(-3.0, 3.0)
        };
        self.prior
            + sat(self.names, 2.5)
            + sat(self.speech, 3.0)
            + sat(self.address, 1.5)
            + sat(self.english, 1.5)
            + llm
            + look
    }

    pub fn verdict(&self) -> Verdict {
        let l = self.log_odds();
        let gender = if l >= GENDER_AT {
            "male"
        } else if l <= -GENDER_AT {
            "female"
        } else if self.llm_neutral as usize > self.llm.len() {
            "neutral"
        } else {
            "unknown"
        };
        let confidence = 1.0 / (1.0 + (-l.abs()).exp());
        Verdict { gender: gender.into(), confidence }
    }

    fn summary(&self) -> String {
        format!(
            "L={:+.2} (prior {:+.1} name {:+.1} speech {:+.1} addr {:+.1} en {:+.1} llm {:+.1}/{} look {:.2}/{})",
            self.log_odds(),
            self.prior,
            sat(self.names, 2.5),
            sat(self.speech, 3.0),
            sat(self.address, 1.5),
            sat(self.english, 1.5),
            mean(&self.llm) * LLM_GENDER,
            self.llm.len(),
            mean(&self.looks),
            self.looks.len()
        )
    }
}

impl Engine {
    pub fn new() -> Self {
        Self { use_intros: true, ..Default::default() }
    }

    /// The speaker's gender evidence so far (dev harness).
    pub fn evidence(&self, key: &str) -> Option<&Evidence> {
        self.chars.get(key).map(|m| &m.ev)
    }

    /// One line on screen: who says it, what it tells about everyone's
    /// gender, and the cast updates that follow (in `file`; the caller
    /// saves). With `auto_cast` off, only known characters are resolved and
    /// nothing is recorded. Blocking: may ask the LLM and decision model.
    pub fn observe(
        &mut self,
        file: &mut CastFile,
        line: &Line,
        o: &dyn Oracles,
        voices: &[VoiceInfo],
        auto_cast: bool,
    ) -> Outcome {
        self.line += 1;
        let mut out = Outcome::default();
        let plate = line.plate.map(str::trim).filter(|p| !p.is_empty());
        let Some(plate) = plate else {
            self.narration_cues(line);
            if auto_cast {
                self.address_cues(file, None, line);
            }
            self.push(None, None, line);
            return out;
        };
        if cast::is_unknown_plate(plate) {
            out.kind = Kind::Hidden;
            if auto_cast {
                out.key = self.hidden_speaker(file, line, o, &mut out.evidence);
                self.address_cues(file, out.key.as_deref(), line);
            }
            self.push(out.key.clone(), Some("???"), line);
            return out;
        }
        let pk = cast::plate_key(plate);
        if !auto_cast {
            out.key = cast::resolve(file, plate);
            out.kind = if out.key.is_some() { Kind::Known(Found::Key) } else { Kind::Uncast };
            self.push(out.key.clone(), Some(plate), line);
            return out;
        }
        let key = match cast::identify(file, plate, line.display) {
            Some((k, how)) => {
                out.kind = Kind::Known(how);
                out.structural = how != Found::Key && how != Found::Alias;
                k
            }
            None => {
                out.structural = true;
                match self.renamed(file, &pk, line, o, &mut out.evidence) {
                    Some(k) if cast::add_alias(file, &pk, &k) => {
                        out.kind = Kind::Renamed;
                        k
                    }
                    _ => {
                        cast::add_character(file, &pk, line.display.unwrap_or(plate));
                        out.kind = Kind::New;
                        pk.clone()
                    }
                }
            }
        };
        if !file.characters.contains_key(&key) {
            // Evicted at the cast's size cap; nothing to speak with.
            self.push(None, Some(plate), line);
            return out;
        }
        self.address_cues(file, Some(&key), line);
        let (verdict, recast, summary) = self.speaker_line(file, &key, &pk, line, o, voices);
        out.changed = true;
        out.structural |= recast.is_some();
        out.recast = recast;
        out.verdict = Some(verdict);
        if !out.evidence.is_empty() {
            out.evidence.push_str("; ");
        }
        out.evidence.push_str(&summary);
        self.push(Some(key.clone()), Some(plate), line);
        out.key = Some(key);
        out
    }

    fn push(&mut self, key: Option<String>, label: Option<&str>, line: &Line) {
        if self.recent.len() >= RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(Seen {
            key,
            label: label.map(str::to_string),
            source: line.source.to_string(),
            english: line.english.to_string(),
        });
    }

    /// Everything a known character's own line adds: name, speech and
    /// self-introduction cues, a look and trait guesses while unsure; then
    /// the verdict goes to the cast entry.
    fn speaker_line(
        &mut self,
        file: &mut CastFile,
        key: &str,
        pk: &str,
        line: &Line,
        o: &dyn Oracles,
        voices: &[VoiceInfo],
    ) -> (Verdict, Option<Recast>, String) {
        let now = self.line;
        let entry = file.characters.get_mut(key).expect("checked by the caller");
        entry.lines_seen = entry.lines_seen.saturating_add(1);
        if !entry.manual {
            if let Some(d) = line.display.map(str::trim).filter(|d| !d.is_empty()) {
                entry.name = d.chars().take(48).collect();
            }
        }
        let (old_gender, old_conf) = (entry.gender.clone(), entry.gender_confidence);
        let names: Vec<String> = [key, pk, line.display.unwrap_or("")]
            .into_iter()
            .filter(|n| !n.trim().is_empty())
            .map(str::to_string)
            .collect();
        for name in self_introductions(line.source, line.english) {
            if cast::resolve(file, &name).is_none_or(|k| k == key) && !names.contains(&name) {
                if self.intros.len() >= INTROS_MAX {
                    if let Some(oldest) = self.intros.iter().min_by_key(|(_, (_, at))| *at).map(|(k, _)| k.clone()) {
                        self.intros.remove(&oldest);
                    }
                }
                self.intros.insert(name, (key.to_string(), now));
            }
        }
        let m = self.chars.entry(key.to_string()).or_default();
        if !m.primed {
            m.primed = true;
            let conf = if old_conf > 0.5 { old_conf } else { 0.7 };
            m.ev.prior = match cast_gender(&old_gender) {
                Some(sign) => sign * logit(conf).min(3.0) * PRIOR_SCALE,
                None => 0.0,
            };
        }
        for n in &names {
            if m.named.insert(n.clone()) {
                m.ev.names += name_cues(n);
            }
        }
        m.ev.speech += speech_cues(line.source);
        let own = [line.source.trim(), line.english.trim()]
            .into_iter()
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" → ");
        if !own.is_empty() && !m.lines.contains(&own) {
            if m.lines.len() >= OWN_LINES {
                m.lines.pop_front();
            }
            m.lines.push_back(own);
        }
        m.last_line = now;

        // The slower evidence while it matters: a look at the screen and
        // the LLM's guess, side by side.
        let unsure = m.ev.verdict().confidence < 0.97;
        let want_traits = m.trait_tries < TRAIT_TRIES
            && (m.trait_tries == 0 || (unsure && now - m.trait_line >= TRAIT_RETRY_LINES));
        let want_look = unsure && m.ev.looks.len() < LOOKS_MAX;
        let want_ref = self.look_same && m.refs.len() < REFS;
        let decider = if want_look || want_ref { o.decider() } else { None };
        let frame = decider.as_ref().and_then(|_| o.frame());
        if want_ref {
            if let Some(f) = &frame {
                m.refs.push(Arc::clone(f));
            }
        }
        let display = line.display.unwrap_or(pk).to_string();
        let prompt_lines: Vec<String> = m.lines.iter().cloned().collect();
        if want_traits {
            m.trait_tries += 1;
            m.trait_line = now;
        }
        let (traits, look) = std::thread::scope(|s| {
            let look = s.spawn(|| match (&decider, &frame) {
                (Some(d), Some(f)) if want_look => look_gender(d, f, &display, line.source),
                _ => None,
            });
            let traits = want_traits
                .then(|| {
                    let (system, user) = cast::traits_prompt(&display, &prompt_lines);
                    o.complete(&system, &user, TRAITS_MAX_TOKENS).and_then(|r| cast::parse_traits(&r))
                })
                .flatten();
            (traits, look.join().ok().flatten())
        });
        let m = self.chars.get_mut(key).expect("inserted above");
        if let Some(t) = traits {
            match t.gender.as_str() {
                "male" => m.ev.llm.push(1.0),
                "female" => m.ev.llm.push(-1.0),
                "neutral" => m.ev.llm_neutral += 1,
                _ => {}
            }
            if !t.age.is_empty() {
                m.traits.age = t.age;
            }
            if !t.tone.is_empty() {
                m.traits.tone = t.tone;
            }
        }
        if let Some(p) = look {
            m.ev.looks.push(p);
        }
        let verdict = m.ev.verdict();
        let summary = m.ev.summary();
        let recast = cast::settle(file, key, &verdict, &m.traits, voices);
        (verdict, recast, summary)
    }

    /// Narration right after a character's line: "she said" / "his voice"
    /// in English lean that character's gender a little.
    fn narration_cues(&mut self, line: &Line) {
        let Some(key) = self.recent.back().and_then(|s| s.key.clone()) else { return };
        let (mut he, mut she) = (0, 0);
        for w in line.english.split(|c: char| !c.is_alphabetic()) {
            match w.to_lowercase().as_str() {
                "he" | "him" | "his" | "himself" => he += 1,
                "she" | "her" | "hers" | "herself" => she += 1,
                _ => {}
            }
        }
        let cue = match (he > 0, she > 0) {
            (true, false) => 0.4,
            (false, true) => -0.4,
            _ => return,
        };
        if let Some(m) = self.chars.get_mut(&key) {
            m.ev.english += cue;
        }
    }

    /// How a line addresses known characters by name: 〜くん, 〜ちゃん,
    /// 〜兄さん, Mr. 〜… (not the speaker themself).
    fn address_cues(&mut self, file: &CastFile, speaker: Option<&str>, line: &Line) {
        let names = file
            .characters
            .iter()
            .flat_map(|(k, e)| [(k.as_str(), k.as_str()), (e.name.as_str(), k.as_str())])
            .chain(file.aliases.iter().map(|(a, k)| (a.as_str(), k.as_str())))
            .filter(|(n, k)| !n.trim().is_empty() && Some(*k) != speaker);
        let mut hits: HashMap<&str, f32> = HashMap::new();
        for (name, key) in names {
            let cue = address_cue(line.source, name) + address_cue_en(line.english, name);
            if cue != 0.0 {
                let h = hits.entry(key).or_insert(0.0);
                // Several spellings of one mention count once.
                if cue.abs() > h.abs() {
                    *h = cue;
                }
            }
        }
        for (key, cue) in hits {
            if let Some(m) = self.chars.get_mut(key) {
                m.ev.address += cue;
            }
        }
    }

    /// Characters who spoke recently enough to be the one behind a new or
    /// hidden plate, most recent first.
    fn candidates(&self, file: &CastFile, exclude: Option<&str>) -> Vec<String> {
        let mut c: Vec<(&String, u64)> = self
            .chars
            .iter()
            .filter(|(k, m)| {
                (self.look_all || self.line - m.last_line <= CANDIDATE_LINES)
                    && file.characters.contains_key(*k)
                    && Some(k.as_str()) != exclude
            })
            .map(|(k, m)| (k, m.last_line))
            .collect();
        c.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        let max = if self.look_all { usize::MAX } else { MAX_CANDIDATES };
        c.into_iter().take(max).map(|(k, _)| k.clone()).collect()
    }

    /// A plate not seen before (`pk`): the known character it is, when the
    /// evidence is strong (self-introduction, LLM, look). None: someone new.
    fn renamed(&mut self, file: &CastFile, pk: &str, line: &Line, o: &dyn Oracles, ev: &mut String) -> Option<String> {
        let mut cands = self.candidates(file, None);
        // (a) They called themselves this earlier this session — however
        // long ago (a code name is often given scenes before it's used).
        let display_key = line.display.map(cast::plate_key).unwrap_or_default();
        let introduced: Vec<String> = [pk, display_key.as_str()]
            .into_iter()
            .filter(|k| !k.is_empty() && self.use_intros)
            .filter_map(|k| self.intros.get(k).map(|(who, _)| who.clone()))
            .filter(|who| file.characters.contains_key(who))
            .collect();
        for who in &introduced {
            if !cands.contains(who) {
                cands.push(who.clone());
            }
        }
        if cands.is_empty() {
            return None;
        }
        let mut score: Vec<f32> = vec![RENAME_PRIOR; cands.len()];
        for who in &introduced {
            if let Some(i) = cands.iter().position(|c| c == who) {
                score[i] = RENAME_PRIOR + INTRO;
                ev.push_str(&format!("intro→{who} "));
            }
        }
        self.weigh(file, &cands, &mut score, line, false, o, ev)
    }

    /// A "???" plate: the known character speaking, if the evidence says so.
    fn hidden_speaker(&mut self, file: &CastFile, line: &Line, o: &dyn Oracles, ev: &mut String) -> Option<String> {
        let cands = self.candidates(file, None);
        if cands.is_empty() {
            return None;
        }
        let mut score: Vec<f32> = vec![HIDDEN_PRIOR; cands.len()];
        // Naming themself: "俺だよ、セブンだ".
        for name in self_introductions(line.source, line.english) {
            let who = cast::resolve(file, &name).or_else(|| self.intros.get(&name).map(|(k, _)| k.clone()));
            if let Some(i) = who.and_then(|w| cands.iter().position(|c| *c == w)) {
                score[i] = score[i].max(HIDDEN_PRIOR + INTRO);
                ev.push_str(&format!("names self→{} ", cands[i]));
            }
        }
        self.weigh(file, &cands, &mut score, line, true, o, ev)
    }

    /// (b) the LLM and (c) the decision model on top of `score`, unless
    /// it's already decided; the winner if it clears MERGE_AT by
    /// MERGE_MARGIN.
    #[allow(clippy::too_many_arguments)]
    fn weigh(
        &self,
        file: &CastFile,
        cands: &[String],
        score: &mut [f32],
        line: &Line,
        hidden: bool,
        o: &dyn Oracles,
        ev: &mut String,
    ) -> Option<String> {
        let decided = |score: &[f32]| -> Option<usize> {
            let mut order: Vec<usize> = (0..score.len()).collect();
            order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
            let best = order[0];
            let second = order.get(1).map_or(f32::NEG_INFINITY, |&i| score[i]);
            (score[best] >= MERGE_AT && score[best] - second.max(RENAME_PRIOR.min(HIDDEN_PRIOR)) >= MERGE_MARGIN)
                .then_some(best)
        };
        // A self-introduction this clear needs no second opinion.
        if let Some(i) = decided(score).filter(|&i| score[i] >= MERGE_AT + 1.0) {
            return Some(cands[i].clone());
        }
        let asked = self.same_llm.then(|| {
            let (system, user) = same_as_prompt(file, cands, &self.recent, line, hidden);
            o.complete(&system, &user, SAME_MAX_TOKENS).and_then(|r| parse_same_as(&r, cands, file))
        });
        match asked.flatten() {
            Some((Some(i), conf)) => {
                score[i] += LLM_PICK * (2.0 * conf - 1.0);
                ev.push_str(&format!("llm→{}@{conf:.2} ", cands[i]));
            }
            Some((None, conf)) => {
                for s in score.iter_mut() {
                    *s += LLM_NONE * conf;
                }
                ev.push_str(&format!("llm→none@{conf:.2} "));
            }
            None => {}
        }
        if self.look_same {
            if let (Some(d), Some(frame)) = (o.decider(), o.frame()) {
                // The best few with a reference frame.
                let mut order: Vec<usize> = (0..cands.len()).collect();
                order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
                for i in order.into_iter().take(if self.look_all { usize::MAX } else { 3 }) {
                    let Some(r) = self.chars.get(&cands[i]).and_then(|m| m.refs.last()) else { continue };
                    if let Some(p) = look_same(&d, r, &frame) {
                        score[i] += (LOOK_SAME * logit(p)).clamp(-LOOK_SAME_CAP, LOOK_SAME_CAP);
                        ev.push_str(&format!("look {}={p:.2} ", cands[i]));
                    }
                }
            }
        }
        let best = decided(score)?;
        Some(cands[best].clone())
    }
}

/// +1 male, −1 female, None otherwise.
fn cast_gender(g: &str) -> Option<f32> {
    match g.trim() {
        "male" => Some(1.0),
        "female" => Some(-1.0),
        _ => None,
    }
}

// ------------------------------------------------------------------ cues

fn nfkc(s: &str) -> String {
    s.nfkc().map(|(c, _)| c).collect()
}

fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FA}')
}

fn is_hiragana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}')
}

fn is_katakana(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FA}' | 'ー')
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '々')
}

/// Ends a clause: sentence punctuation, quotes, ellipses, the comma.
fn is_clause_end(c: char) -> bool {
    matches!(
        c,
        '。' | '!' | '?' | '…' | '‥' | '」' | '』' | ')' | '、' | ',' | '.' | '~' | '〜' | '♪' | '―' | '—' | '\n'
    )
}

/// `word` stands alone in `t`: not glued to kana before it, followed by a
/// particle, punctuation or the end.
fn has_word(t: &[char], word: &str, follow: &str) -> bool {
    let w: Vec<char> = word.chars().collect();
    if w.is_empty() || t.len() < w.len() {
        return false;
    }
    (0..=t.len() - w.len()).any(|i| {
        t[i..i + w.len()] == w[..]
            && (i == 0 || !is_kana(t[i - 1]) || !is_kana(w[0]))
            && t.get(i + w.len()).is_none_or(|&n| follow.contains(n) || is_clause_end(n) || n == ' ')
    })
}

const PARTICLES: &str = "はがのもにをとやへでたっだ";

/// Gender cues in a character's own Japanese line (log-odds, male +):
/// first-person pronouns (俺/僕 male, あたし female; 私 says nothing),
/// rough or feminine sentence endings (ぜ/ぞ/じゃねえ, わ/わよ/かしら/のよ),
/// second-person pronouns (お前, てめえ). Each cue once per line; capped.
pub fn speech_cues(source: &str) -> f32 {
    let t: Vec<char> = nfkc(source).chars().filter(|c| !c.is_whitespace()).collect();
    if !t.iter().any(|&c| is_kana(c) || is_kanji(c)) {
        return 0.0;
    }
    let mut s = 0.0f32;
    const FIRST: &[(&str, f32)] = &[
        ("俺", 1.2), ("おれ", 1.2), ("オレ", 1.2), ("僕", 0.9), ("ぼく", 0.9), ("ボク", 0.9),
        ("わし", 0.9), ("ワシ", 0.9), ("儂", 1.0), ("拙者", 1.0), ("吾輩", 1.0), ("我輩", 1.0),
        ("あたし", -1.2), ("アタシ", -1.2), ("あたい", -1.0), ("わたくし", -0.2),
    ];
    let mut first = (0.0f32, 0.0f32);
    for &(w, v) in FIRST {
        if has_word(&t, w, PARTICLES) {
            if v > 0.0 { first.0 = first.0.max(v) } else { first.1 = first.1.min(v) }
        }
    }
    s += first.0 + first.1;
    const SECOND: &[(&str, f32)] = &[
        ("おまえ", 0.4), ("お前", 0.4), ("てめえ", 0.6), ("てめぇ", 0.6), ("テメエ", 0.6), ("テメェ", 0.6),
        ("貴様", 0.5), ("おめえ", 0.6), ("くそ", 0.3), ("クソ", 0.3),
    ];
    s += SECOND.iter().filter(|(w, _)| has_word(&t, w, PARTICLES)).map(|&(_, v)| v).fold(0.0, f32::max);
    let joined: String = t.iter().collect();
    if ["やがる", "やがれ", "やがって", "やがった", "やがらね"].iter().any(|w| joined.contains(w)) {
        s += 0.6;
    }
    // Sentence-final particles, clause by clause.
    let mut endings = (0.0f32, 0.0f32);
    let mut add = |v: f32| {
        if v > 0.0 { endings.0 = endings.0.max(v) } else { endings.1 = endings.1.min(v) }
    };
    for clause in t.split(|&c| is_clause_end(c)) {
        let c: Vec<char> = clause.iter().copied().filter(|&ch| !matches!(ch, 'ー' | '〜' | '~' | 'っ' | 'ッ')).collect();
        let n = c.len();
        if n == 0 {
            continue;
        }
        let ends = |w: &str| {
            let w: Vec<char> = w.chars().collect();
            n >= w.len() && c[n - w.len()..] == w[..]
        };
        let before = |k: usize| if n > k { Some(c[n - 1 - k]) } else { None };
        if ends("かしら") {
            add(-0.9);
        } else if ends("わよ") || ends("わね") {
            add(-0.8);
        } else if ends("なさいよ") {
            add(-0.7);
        } else if ends("のよ") || ends("のね") {
            add(if ends("のよ") { -0.6 } else { -0.4 });
        } else if ends("わ") && n >= 3 && before(1).is_some_and(|p| "るただいすくうつぶむぬぐ".contains(p)) {
            add(if ends("だわ") || ends("すわ") { -0.9 } else { -0.6 });
        } else if ends("よ") && n >= 3 && before(1).is_some_and(|p| is_kanji(p) || is_katakana(p)) {
            // Noun + よ without だ: 反対よ, 本当よ.
            add(-0.4);
        } else if ends("そうよ") || ends("もの") && n >= 4 && before(2).is_some_and(|p| "るたいだ".contains(p)) {
            add(-0.3);
        } else if ends("ぜ") && !ends("なぜ") {
            add(0.9);
        } else if (ends("じゃねえ") || ends("じゃねぇ") || ends("ねえよ") || ends("ねぇよ") || ends("ねえぞ"))
            || ((ends("ねえ") || ends("ねぇ")) && n >= 4 && before(2).is_some_and(is_hiragana) && before(2) != Some('の'))
        {
            add(0.8);
        } else if ends("ぞ") && !ends("どうぞ") {
            add(0.5);
        } else if ends("だろ") || ends("かい") && n >= 3 || ends("だい") && n >= 3 {
            add(0.4);
        } else if ["かもしれん", "すまん", "わからん", "知らん", "かねん", "ならん", "せん"].iter().any(|w| ends(w)) && !ends("ません") {
            add(0.3);
        } else if ends("だな") || ends("のさ") || ends("かね") && n >= 3 && !ends("すかね") {
            add(0.3);
        }
    }
    s += endings.0 + endings.1;
    s.clamp(-1.8, 1.8)
}

/// What a name says about gender (log-odds, male +): Japanese name
/// endings and words (〜子 〜美 〜菜 姫 娘 → female; 〜郎 〜男 〜也 翁 王子 爺 →
/// male), English titles and words in a romanized/translated name (Mr.,
/// Lady, Prince, Girl…). Hair colours and the like say nothing.
pub fn name_cues(name: &str) -> f32 {
    let n = nfkc(name);
    let key: String = n.chars().filter(|c| c.is_alphanumeric()).collect();
    let mut s = 0.0f32;
    if crate::ocr::has_japanese(&key) {
        const CONTAINS: &[(&str, f32)] = &[
            ("王子", 1.5), ("息子", 1.5), ("少年", 1.2), ("爺", 1.5), ("翁", 1.5), ("親父", 1.2),
            ("おやじ", 1.2), ("オヤジ", 1.2), ("兄", 1.2), ("父", 1.2), ("紳士", 1.5), ("坊", 0.8),
            ("僧", 0.8), ("皇帝", 0.8), ("男", 1.2), ("夫人", -1.5), ("女", -1.2), ("姫", -1.5),
            ("娘", -1.5), ("嬢", -1.5), ("婆", -1.5), ("ばあ", -1.2), ("姉", -1.2), ("妹", -1.2),
            ("母", -1.2), ("婦", -1.0), ("妃", -1.2), ("メイド", -1.0), ("シスター", -1.0),
            ("踊り子", -1.0), ("ママ", -1.0), ("パパ", 1.0),
        ];
        let mut rest = key.clone();
        for &(w, v) in CONTAINS {
            if rest.contains(w) {
                s += v;
                // 少女 is 女 once, 王子 isn't 子.
                rest = rest.replace(w, "\u{3000}");
            }
        }
        const NOT_NAME_KO: &[&str] = &[
            "王子", "息子", "男子", "弟子", "様子", "調子", "帽子", "扇子", "菓子", "格子", "椅子", "団子",
            "双子", "拍子", "原子", "電子", "分子", "粒子", "種子", "因子", "獅子", "踊り子",
        ];
        let last = key.chars().last().unwrap_or(' ');
        let ending: f32 = match last {
            '子' if !NOT_NAME_KO.iter().any(|w| key.ends_with(w)) => -1.0,
            '美' | '菜' | '奈' | '香' | '恵' | '花' | '華' | '絵' | '枝' | '乃' | '紗' | '織' | '衣' | '鈴' => -0.8,
            '江' | '代' | '理' | '里' | '穂' | '音' => -0.4,
            '郎' | '彦' | '雄' | '介' | '助' | '輔' | '蔵' | '衛' => 1.2,
            '夫' if !key.ends_with("夫人") => 1.0,
            '也' | '平' | '太' | '吉' | '治' | '斗' | '磨' | '丸' | '司' => 0.8,
            _ => 0.0,
        };
        s += ending;
        if key.chars().count() == 1 {
            if "茜桜椿楓蘭舞雫澪瞳彩栞椛菫萌杏苺桃".contains(last) {
                s -= 0.9;
            } else if "翔誠剛豪勇武隼".contains(last) {
                s += 0.9;
            }
        }
    }
    // English words, also in a Japanese name's translation (Rock Man).
    let words: Vec<String> = n
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    const MALE: &[&str] = &[
        "mr", "sir", "lord", "king", "prince", "uncle", "father", "brother", "grandpa", "grandfather",
        "boy", "man", "guy", "gentleman", "monk", "duke", "baron", "emperor", "son", "husband",
        "mister", "dad", "papa", "gramps", "old-man", "bro", "kun",
    ];
    const FEMALE: &[&str] = &[
        "ms", "mrs", "miss", "lady", "queen", "princess", "aunt", "mother", "sister", "grandma",
        "grandmother", "girl", "woman", "madam", "madame", "maid", "nun", "duchess", "empress", "wife",
        "daughter", "mom", "mama", "granny", "dame", "chan", "hime",
    ];
    let w = if s != 0.0 { 0.5 } else { 1.0 };
    if words.iter().any(|x| MALE.contains(&x.as_str()) || x.ends_with("man") && x.len() > 5) {
        s += 1.2 * w;
    }
    if words.iter().any(|x| FEMALE.contains(&x.as_str()) || x.ends_with("woman")) {
        s -= 1.2 * w;
    }
    s
}

/// How `text` (Japanese) addresses someone called `name`: 〜くん → male,
/// 〜ちゃん → a little female, 〜兄さん / 〜姉さん, 〜嬢, 〜坊ちゃん. 0 when
/// it doesn't (〜さん, 〜様: nothing).
fn address_cue(text: &str, name: &str) -> f32 {
    if !crate::ocr::has_japanese(name) || name.chars().count() > 12 {
        return 0.0;
    }
    let t = nfkc(text);
    let mut best = 0.0f32;
    let mut from = 0;
    while let Some(off) = t[from..].find(name) {
        let at = from + off;
        from = at + name.len();
        // Part of a longer word: 茜色.
        if t[..at].chars().last().is_some_and(is_kanji) && name.chars().count() == 1 {
            continue;
        }
        let rest = &t[from..];
        let cue: f32 = if rest.starts_with("くん") || rest.starts_with("クン") || rest.starts_with('君') {
            0.6
        } else if rest.starts_with("ちゃん") {
            -0.3
        } else if ["兄さん", "兄ちゃん", "兄貴", "にいさん", "にいちゃん", "お兄"].iter().any(|w| rest.starts_with(w)) {
            1.0
        } else if ["姉さん", "姉ちゃん", "ねえさん", "ねえちゃん", "お姉"].iter().any(|w| rest.starts_with(w)) {
            -1.0
        } else if rest.starts_with('嬢') || rest.starts_with("お嬢") {
            -1.0
        } else if rest.starts_with("坊ちゃん") || rest.starts_with("坊") {
            0.8
        } else {
            0.0
        };
        if cue.abs() > best.abs() {
            best = cue;
        }
    }
    best
}

/// English address of `name` (a romanized name): "Mr. Tanaka", "Lady
/// Grace", "Akiya-kun", "Yuki-chan".
fn address_cue_en(text: &str, name: &str) -> f32 {
    let name = name.trim();
    if name.len() < 2 || crate::ocr::has_japanese(name) || !name.chars().any(char::is_alphabetic) {
        return 0.0;
    }
    let low = text.to_lowercase();
    let nl = name.to_lowercase();
    let mut best = 0.0f32;
    let mut from = 0;
    while let Some(off) = low[from..].find(&nl) {
        let at = from + off;
        from = at + nl.len();
        let word_before = low[..at].trim_end_matches(|c: char| !c.is_alphabetic());
        let last_word = word_before.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or("");
        let rest = &low[from..];
        let cue: f32 = if ["mr", "sir", "lord", "mister", "king", "prince", "uncle", "brother"].contains(&last_word) {
            1.0
        } else if ["ms", "mrs", "miss", "lady", "madam", "queen", "princess", "aunt", "sister"].contains(&last_word) {
            -1.0
        } else if rest.starts_with("-kun") {
            0.5
        } else if rest.starts_with("-chan") {
            -0.3
        } else {
            0.0
        };
        if cue.abs() > best.abs() {
            best = cue;
        }
    }
    best
}

const FIRST_PERSON: &[&str] = &[
    "俺", "おれ", "オレ", "僕", "ぼく", "ボク", "私", "わたし", "わたくし", "あたし", "アタシ", "わし",
    "ワシ", "儂", "あたい", "拙者", "我輩", "吾輩",
];
/// After a name: it's being given ("…でいこう", "…と呼んで").
const NAMING: &[&str] = &[
    "でいこう", "でいく", "でいい", "がいい", "にする", "にしよう", "と呼", "って呼",
    "と申", "といい", "と言い", "って言", "という", "っていう", "って名", "と名乗", "で頼", "とかな",
    "とでも", "で", "さ", "!", "。",
];
const NEGATION: &[&str] = &["じゃな", "ではな", "じゃね", "じゃあり", "ではあり"];

/// Names a speaker gives themself in a line, as plate keys:
/// "たとえば俺だったら【セブン】とかな", "だったら俺は【サンタ】でいこう",
/// "ぼくのことは【ニルス】と呼んでもらいたい", "私は四葉がいいな", "セブンと呼んで
/// くれ", "I'm Seven", "Call me Seven". A reading in brackets
/// ("【一宮(イチミヤ)】") gives both. Not: other people's names ("あいつは
/// セブンだ"), negations ("俺はセブンじゃない").
pub fn self_introductions(source: &str, english: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |raw: &str| {
        let raw = raw.trim();
        // "一宮(イチミヤ)" → 一宮, イチミヤ.
        let (main, reading) = match raw.split_once(['(', '（']) {
            Some((m, r)) => (m, r.trim_end_matches([')', '）'])),
            None => (raw, ""),
        };
        for n in [main, reading] {
            let k = cast::plate_key(n);
            if !k.is_empty() && k.chars().count() <= 12 && !cast::is_unknown_plate(n) && !out.contains(&k) {
                out.push(k);
            }
        }
    };
    let t: Vec<char> = nfkc(source).chars().filter(|c| !c.is_whitespace()).collect();
    let starts = |at: usize, w: &str| {
        let w: Vec<char> = w.chars().collect();
        t.len() >= at + w.len() && t[at..at + w.len()] == w[..]
    };
    let follows_naming = |at: usize| {
        // Skip a reading "(…)" and dashes.
        let mut i = at;
        while i < t.len() && matches!(t[i], '―' | '—' | 'ー' | '-') {
            i += 1;
        }
        let tail: String = t[i.min(t.len())..].iter().take(8).collect();
        // "だ"/"です" end the sentence ("俺はセブンだ。"), not a clause
        // ("俺はセブンだと思う": I think it's Seven).
        let copula = |w: &str, ok: &str| {
            tail.strip_prefix(w).is_some_and(|r| r.chars().next().is_none_or(|c| is_clause_end(c) || ok.contains(c)))
        };
        !NEGATION.iter().any(|n| tail.starts_with(n) || tail.contains(n) && tail.find(n) < Some(4))
            && (i >= t.len()
                || copula("です", "よね")
                || copula("だ", "よぜぞなね")
                || NAMING.iter().any(|w| tail.starts_with(w))
                || tail.starts_with(['、', '…', '?']))
    };
    for (i, _) in t.iter().enumerate() {
        let Some(fp) = FIRST_PERSON.iter().find(|w| starts(i, w)) else { continue };
        // A kana pronoun inside a word (これおれ…) doesn't count.
        if i > 0 && is_kana(t[i - 1]) && is_kana(fp.chars().next().unwrap_or(' ')) {
            continue;
        }
        let after = i + fp.chars().count();
        // Within the same sentence, a few characters on.
        let window_end = (after..t.len().min(after + 14))
            .find(|&j| matches!(t[j], '。' | '!' | '?'))
            .unwrap_or(t.len().min(after + 14));
        // A bracketed name: 俺は【サンタ】でいこう.
        let mut j = after;
        while j < window_end {
            if let Some(close) = match t[j] {
                '【' => Some('】'),
                '『' => Some('』'),
                '「' => Some('」'),
                '[' => Some(']'),
                '〈' => Some('〉'),
                _ => None,
            } {
                if let Some(end) = (j + 1..t.len().min(j + 20)).find(|&e| t[e] == close) {
                    let name: String = t[j + 1..end].iter().collect();
                    if follows_naming(end + 1) && !name.is_empty() {
                        add(&name);
                    }
                    j = end;
                }
            }
            j += 1;
        }
        // 俺はセブンだ / 私の名前は四葉です / 俺の名はセブン.
        for lead in ["の名前は", "の名は", "のことは", "は"] {
            if !starts(after, lead) {
                continue;
            }
            let from = after + lead.chars().count();
            let run: usize = t[from..]
                .iter()
                .take_while(|&&c| is_katakana(c) || is_kanji(c))
                .count();
            if (1..=8).contains(&run) && follows_naming(from + run) {
                let name: String = t[from..from + run].iter().collect();
                // "俺は男だ" names nothing; a lone common noun rarely is a name.
                if run >= 2 || !"男女人方奴者".contains(&name) {
                    add(&name);
                }
            }
            break;
        }
    }
    // Xと呼んでくれ — "call me X" (not "call him X": をXと).
    for k in 0..t.len() {
        if !(starts(k, "と呼んで") || starts(k, "って呼んで") || starts(k, "と呼べ")) {
            continue;
        }
        let end = if t[k.saturating_sub(1)] == '】' || t[k.saturating_sub(1)] == '』' { k - 1 } else { k };
        let run = t[..end].iter().rev().take_while(|&&c| is_katakana(c) || is_kanji(c)).count();
        if (1..=8).contains(&run) {
            let start = end - run;
            let open = start > 0 && matches!(t[start - 1], '【' | '『');
            let lead = if open { start - 1 } else { start };
            if lead == 0 || t[lead - 1] != 'を' {
                add(&t[start..end].iter().collect::<String>());
            }
        }
    }
    // English: "I'm Seven", "call me Seven", "my name is Seven".
    let words: Vec<&str> = english.split_whitespace().collect();
    for (i, w) in words.iter().enumerate() {
        let low = w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string();
        let lead = match (low.as_str(), words.get(i + 1).map(|n| n.to_lowercase())) {
            ("i'm" | "i’m", _) => 1,
            ("am", _) if i > 0 && words[i - 1].eq_ignore_ascii_case("i") => 1,
            ("me", _) if i > 0 && words[i - 1].to_lowercase().starts_with("call") => 1,
            ("name's" | "name’s", _) => 1,
            ("is", _) if i > 1 && words[i - 1].eq_ignore_ascii_case("name") && words[i - 2].eq_ignore_ascii_case("my") => 1,
            ("be" | "by" | "with", _) if i > 0 && ["i'll", "i’ll", "go", "i"].contains(&words[i - 1].to_lowercase().as_str()) => 1,
            _ => 0,
        };
        if lead == 0 {
            continue;
        }
        let mut name: Vec<&str> = Vec::new();
        for n in words.iter().skip(i + 1).take(2) {
            let clean = n.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'');
            if clean.chars().next().is_some_and(char::is_uppercase) && !["I", "A", "The", "Not", "Just", "So", "Here"].contains(&clean) {
                name.push(clean);
                if n.ends_with([',', '.', '!', '?', '"', '”', ']']) {
                    break;
                }
            } else {
                break;
            }
        }
        if !name.is_empty() {
            add(&name.join(" "));
        }
    }
    out
}

// ------------------------------------------------------------------ LLM

const SAME_SYSTEM: &str = "\
You keep track of who is who in a Japanese video game's story. A name plate shows who speaks. Games often show a character under a nickname or a description first (\"Rock Man\", \"Girl\") and switch the plate to their real name or a chosen code name once it's revealed; a plate can also hide the name as \"???\".
Decide whether the speaker of the NEW plate is one of the listed characters (the same person under another name) or someone else.
Same person: that character introduced themself with this name (\"I'm X\", \"call me X\", 俺はXだ, Xと呼んでくれ), or the others started calling them X, or the line plainly continues that character's speech.
Someone else: the new name talks to that character, or is introduced by someone else as a newcomer, or nothing links them. Most new names are new people: say null unless the link is clear.
Answer with ONE line of compact JSON and nothing else: {\"same_as\": <number of the listed character, or null>, \"confidence\": <0.0 to 1.0>}";

fn clip(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let flat = flat.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(max) {
        Some((cut, _)) => format!("{}…", &flat[..cut]),
        None => flat,
    }
}

fn shown_name(file: &CastFile, key: &str) -> String {
    match file.characters.get(key).map(|e| e.name.trim()).filter(|n| !n.is_empty() && *n != key) {
        Some(name) => format!("{key} = {}", clip(name, 32)),
        None => key.to_string(),
    }
}

/// (system, user) for the same-person question about a new or hidden
/// plate; answer with `parse_same_as`.
fn same_as_prompt(file: &CastFile, cands: &[String], recent: &VecDeque<Seen>, line: &Line, hidden: bool) -> (String, String) {
    let mut user = String::from("Characters met so far (number. name plate = English name):\n");
    for (i, k) in cands.iter().enumerate() {
        let mut row = format!("{}. {}", i + 1, shown_name(file, k));
        let other: Vec<&str> = cast::aliases_of(file, k).into_iter().take(3).collect();
        if !other.is_empty() {
            row.push_str(&format!(" (also called {})", other.join(", ")));
        }
        user.push_str(&row);
        user.push('\n');
    }
    user.push_str("\nRecent lines, oldest first (name plate: line → English):\n");
    let skip = recent.len().saturating_sub(PROMPT_LINES);
    for s in recent.iter().skip(skip) {
        let who = match (&s.key, &s.label) {
            (Some(k), _) => k.clone(),
            (None, Some(l)) => l.clone(),
            (None, None) => "(narration)".to_string(),
        };
        user.push_str(&format!(
            "{who}: {} → {}\n",
            clip(&s.source, PROMPT_SOURCE_CHARS),
            clip(&s.english, PROMPT_ENGLISH_CHARS)
        ));
    }
    let plate = line.plate.unwrap_or("???").trim();
    if hidden {
        user.push_str("\nNEW name plate: ??? (the speaker's name is hidden)\n");
    } else {
        match line.display.filter(|d| !d.trim().is_empty()) {
            Some(d) => user.push_str(&format!("\nNEW name plate: {plate} = {}\n", clip(d, 32))),
            None => user.push_str(&format!("\nNEW name plate: {plate}\n")),
        }
    }
    user.push_str(&format!(
        "Its line: {} → {}\nJSON:",
        clip(line.source, PROMPT_SOURCE_CHARS * 2),
        clip(line.english, PROMPT_ENGLISH_CHARS * 2)
    ));
    (SAME_SYSTEM.to_string(), user)
}

/// The same-person answer: (index into `cands` or None for "someone
/// else", confidence). A name instead of a number is matched too. None
/// when unusable.
fn parse_same_as(output: &str, cands: &[String], file: &CastFile) -> Option<(Option<usize>, f32)> {
    let text = match output.rfind("</think>") {
        Some(i) => &output[i + "</think>".len()..],
        None => output,
    };
    let obj = cast::json_objects(text)
        .into_iter()
        .find_map(|o| serde_json::from_str::<serde_json::Value>(o).ok().filter(serde_json::Value::is_object))?;
    let conf = match obj.get("confidence") {
        Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(0.5) as f32,
        Some(serde_json::Value::String(s)) => s.trim().trim_end_matches('%').parse::<f32>().unwrap_or(0.5),
        _ => 0.5,
    };
    let conf = if conf > 1.0 { conf / 100.0 } else { conf }.clamp(0.0, 1.0);
    let pick = match obj.get("same_as")? {
        serde_json::Value::Null => None,
        serde_json::Value::Bool(false) => None,
        serde_json::Value::Number(n) => {
            let i = n.as_u64()? as usize;
            (1..=cands.len()).contains(&i).then(|| i - 1)
        }
        serde_json::Value::String(s) => {
            let s = s.trim();
            if s.is_empty() || ["null", "none", "no", "nobody"].contains(&s.to_lowercase().as_str()) {
                None
            } else if let Ok(i) = s.trim_start_matches('#').parse::<usize>() {
                (1..=cands.len()).contains(&i).then(|| i - 1)
            } else {
                let s = s.split(['=', '(']).next().unwrap_or(s).trim();
                let k = cast::resolve(file, s)?;
                cands.iter().position(|c| *c == k)
            }
        }
        _ => return None,
    };
    Some((pick, conf))
}

// ------------------------------------------------------------------ looks

/// p(male) of the speaking character, from one frame of the screen.
pub(crate) fn look_gender(d: &decide::Decider, frame: &RgbaImage, display: &str, source: &str) -> Option<f32> {
    let state = serde_json::json!({ "speaker": display, "line": clip(source, 200) }).to_string();
    let q = [decide::Question::choice(
        "gender",
        "What is the gender of the speaking character named in the state (shown on screen)?",
        &[("male", "male"), ("female", "female")],
    )];
    let ans = d.decide(&state, Some(frame), &q).ok()?;
    let a = ans.first()?;
    let (m, f) = (a.prob("male"), a.prob("female"));
    (m + f > 0.0).then(|| m / (m + f))
}

/// p(the character speaking now is the one in the reference frame).
fn look_same(d: &decide::Decider, reference: &RgbaImage, frame: &RgbaImage) -> Option<f32> {
    let pair = side_by_side(reference, frame);
    let q = [decide::Question::noul(
        "same",
        "Two game screenshots side by side. Is the character who is speaking on the right the same person as the character speaking on the left?",
    )];
    let ans = d.decide("Left: an earlier line. Right: the line now.", Some(&pair), &q).ok()?;
    Some(ans.first()?.yes())
}

/// Two frames side by side in one ≤ 640×360 image.
pub fn side_by_side(a: &RgbaImage, b: &RgbaImage) -> RgbaImage {
    const W: u32 = 316;
    const H: u32 = 356;
    let fit = |img: &RgbaImage| {
        let (w, h) = img.dimensions();
        let f = (W as f32 / w.max(1) as f32).min(H as f32 / h.max(1) as f32).min(1.0);
        let (nw, nh) = (((w as f32 * f) as u32).max(1), ((h as f32 * f) as u32).max(1));
        image::imageops::thumbnail(img, nw, nh)
    };
    let (a, b) = (fit(a), fit(b));
    let height = a.height().max(b.height());
    let gap = 8;
    let mut out = RgbaImage::from_pixel(a.width() + gap + b.width(), height, image::Rgba([0, 0, 0, 255]));
    image::imageops::overlay(&mut out, &a, 0, ((height - a.height()) / 2) as i64);
    image::imageops::overlay(&mut out, &b, (a.width() + gap) as i64, ((height - b.height()) / 2) as i64);
    out
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_cue_signs() {
        assert!(speech_cues("チッ……嫌な話だぜ。") > 0.5);
        assert!(speech_cues("こっちもだ。くそ、どこもかしこも開きやがらねぇ。") > 0.8);
        assert!(speech_cues("俺の数字は(5)だ。") > 1.0);
        assert!(speech_cues("これが、ぼくの、考えだ……。") > 0.5);
        assert!(speech_cues("だったら私は【八代(ヤシロ)】で頼むわ。") < -0.4);
        assert!(speech_cues("2枚とも数字は書かれてないのね。") < -0.3);
        assert!(speech_cues("ちょっと、いきなり暴れないでよ!びっくりするでしょ!?") <= 0.0);
        assert!(speech_cues("さっきも似たようなこと言ったけど、私は反対よ。") < -0.3);
        assert!(speech_cues("あたしも行くわよ!") < -1.5);
        assert!(speech_cues("ほら、よく見てみなさいよ。") < -0.5);
        // 私 and polite speech say nothing; なぜ isn't ぜ, うわ isn't わ.
        assert_eq!(speech_cues("私のパングルナンバーは(1)だ。"), 0.0);
        assert_eq!(speech_cues("電気がきてないんですかね?"), 0.0);
        assert_eq!(speech_cues("なぜ?"), 0.0);
        assert_eq!(speech_cues("うわ……"), 0.0);
        assert_eq!(speech_cues("どうぞ。"), 0.0);
        assert_eq!(speech_cues("ねえ、こっち。後ろの方も見てよ。"), 0.0);
        assert_eq!(speech_cues("Hello there."), 0.0);
    }

    #[test]
    fn name_cue_signs() {
        assert!(name_cues("岩男") > 1.0);
        assert!(name_cues("獅子翁") > 1.0);
        assert!(name_cues("王子") > 1.0);
        assert!(name_cues("淳平") > 0.5);
        assert!(name_cues("踊り子") < -0.5);
        assert!(name_cues("茜") < -0.5);
        assert!(name_cues("雪菜") < -0.5);
        assert!(name_cues("花子") < -0.5);
        assert!(name_cues("少女") < -1.0);
        assert!(name_cues("Mr. Tanaka") > 1.0);
        assert!(name_cues("Lady Grace") < -1.0);
        assert!(name_cues("Rock Man") > 1.0);
        // Hair colours say nothing (銀髪 is a man, 桃色髪 a woman).
        assert_eq!(name_cues("銀髪"), 0.0);
        assert_eq!(name_cues("Silver Hair"), 0.0);
        assert_eq!(name_cues("セブン"), 0.0);
        assert_eq!(name_cues("鳥の巣"), 0.0);
    }

    #[test]
    fn address_cues_by_others() {
        assert_eq!(address_cue("淳平くん、こっちです!", "淳平"), 0.6);
        assert_eq!(address_cue("ゆきちゃんも来る?", "ゆき"), -0.3);
        assert_eq!(address_cue("淳平さん", "淳平"), 0.0);
        assert_eq!(address_cue("茜色の空", "茜"), 0.0);
        assert_eq!(address_cue_en("Thank you, Mr. Tanaka.", "Tanaka"), 1.0);
        assert_eq!(address_cue_en("Akiya-kun, wait!", "Akiya"), 0.5);
        assert_eq!(address_cue_en("Tanaka left.", "Tanaka"), 0.0);
    }

    #[test]
    fn introductions() {
        let intro = |s: &str| self_introductions(s, "");
        assert_eq!(intro("たとえば俺だったら――【セブン】とかな。"), vec!["セブン"]);
        assert_eq!(intro("だったら俺は【サンタ】でいこう。"), vec!["サンタ"]);
        assert_eq!(intro("だったら私は【八代(ヤシロ)】で頼むわ。"), vec!["八代", "ヤシロ"]);
        assert_eq!(intro("ぼくのことは【ニルス】と呼んでもらいたい。"), vec!["ニルス"]);
        assert_eq!(intro("私は【四葉(ヨツパ)】がいいな。"), vec!["四葉", "ヨツパ"]);
        assert_eq!(intro("俺はセブンだ。"), vec!["セブン"]);
        assert_eq!(intro("私の名前は四葉です。"), vec!["四葉"]);
        assert_eq!(intro("セブンと呼んでくれ。"), vec!["セブン"]);
        // Not introductions.
        assert!(intro("あいつをセブンと呼んでくれ。").is_empty());
        assert!(intro("だったら――【紫】っていうのはどうだろう?").is_empty());
        assert!(intro("(3)番は【サンタ】で……").is_empty());
        assert!(intro("セブン?なんでセブンなんだ?").is_empty());
        assert!(intro("俺はセブンじゃない。").is_empty());
        assert!(intro("俺は男だ。").is_empty());
        assert!(intro("俺はセブンだと思う。").is_empty());
        assert_eq!(intro("俺はセブンだぜ!"), vec!["セブン"]);
        assert!(intro("これで、俺を含めて8人のバングルナンバーが判明したことになるのか。").is_empty());
        assert_eq!(self_introductions("", "Fine. Then I'll go with Santa."), vec!["santa"]);
        assert_eq!(self_introductions("", "Call me Seven, then."), vec!["seven"]);
        assert_eq!(self_introductions("", "My name is Jean-Luc."), vec!["jean luc"]);
        assert!(self_introductions("", "I'm not sure about this.").is_empty());
    }

    #[test]
    fn same_as_answers() {
        let mut f = CastFile::default();
        cast::add_character(&mut f, "岩男", "Rock Man");
        cast::add_character(&mut f, "銀髪", "Silver Hair");
        let cands = vec!["岩男".to_string(), "銀髪".to_string()];
        assert_eq!(parse_same_as(r#"{"same_as": 2, "confidence": 0.9}"#, &cands, &f), Some((Some(1), 0.9)));
        assert_eq!(parse_same_as(r#"{"same_as": null, "confidence": 0.8}"#, &cands, &f), Some((None, 0.8)));
        assert_eq!(parse_same_as(r#"Sure. {"same_as": "岩男", "confidence": "70%"}"#, &cands, &f), Some((Some(0), 0.7)));
        assert_eq!(parse_same_as(r#"{"same_as": 5, "confidence": 1}"#, &cands, &f), Some((None, 1.0)));
        assert_eq!(parse_same_as("no idea", &cands, &f), None);
        let line = Line { plate: Some("セブン"), display: Some("Seven"), source: "おい。", english: "Hey." };
        let (sys, user) = same_as_prompt(&f, &cands, &VecDeque::new(), &line, false);
        assert!(sys.contains("same_as"));
        assert!(user.contains("1. 岩男 = Rock Man") && user.contains("NEW name plate: セブン = Seven"));
    }

    struct NoOracles;
    impl Oracles for NoOracles {
        fn complete(&self, _: &str, _: &str, _: usize) -> Option<String> {
            None
        }
        fn decider(&self) -> Option<Arc<decide::Decider>> {
            None
        }
        fn frame(&self) -> Option<Arc<RgbaImage>> {
            None
        }
    }

    fn voice(id: &str, gender: &str) -> VoiceInfo {
        VoiceInfo {
            id: id.into(),
            name: id.into(),
            gender: gender.into(),
            age: "young".into(),
            accent: "american".into(),
            description: String::new(),
            builtin: true,
        }
    }

    #[test]
    fn renames_after_a_self_introduction() {
        let voices = vec![voice("m1", "male"), voice("m2", "male"), voice("f1", "female"), voice("f2", "female")];
        let mut f = CastFile::default();
        let mut e = Engine::new();
        let say = |e: &mut Engine, f: &mut CastFile, plate: Option<&str>, display: Option<&str>, src: &str| {
            e.observe(f, &Line { plate, display, source: src, english: "" }, &NoOracles, &voices, true)
        };
        let o = say(&mut e, &mut f, Some("岩男"), Some("Rock Man"), "こっちもだ。くそ、開きやがらねぇ。");
        assert_eq!((o.kind, o.key.as_deref()), (Kind::New, Some("岩男")));
        assert_eq!(f.characters["岩男"].gender, "male");
        let rock = f.characters["岩男"].voice_id.clone();
        assert!(rock.starts_with('m'));
        say(&mut e, &mut f, Some("踊り子"), Some("Dancer"), "2枚とも数字は書かれてないのね。");
        assert_eq!(f.characters["踊り子"].gender, "female");
        say(&mut e, &mut f, Some("岩男"), Some("Rock Man"), "たとえば俺だったら――【セブン】とかな。");
        say(&mut e, &mut f, None, None, "(7)番は【セブン】");
        let o = say(&mut e, &mut f, Some("セブン"), Some("Seven"), "そいつをどうするつもりだ……?");
        assert_eq!((o.kind, o.key.as_deref()), (Kind::Renamed, Some("岩男")));
        assert_eq!(f.aliases.get("セブン").map(String::as_str), Some("岩男"));
        assert_eq!(f.characters["岩男"].voice_id, rock);
        assert_eq!(f.characters["岩男"].name, "Seven");
        // Without an introduction (and no LLM), a new name is a new person.
        let o = say(&mut e, &mut f, Some("鳥の巣"), Some("Bird's Nest"), "ぼ、ぼくは、行動するつもりは、ないからだよ。");
        assert_eq!((o.kind, o.key.as_deref()), (Kind::New, Some("鳥の巣")));
        // Hidden speakers aren't cast.
        let o = say(&mut e, &mut f, Some("？？？"), None, "誰だ?");
        assert_eq!((o.kind, o.key), (Kind::Hidden, None));
        assert!(!f.characters.keys().any(|k| k.contains('?')));
        // …unless they name themselves.
        let o = say(&mut e, &mut f, Some("？？？"), None, "俺だよ、【セブン】だ。");
        assert_eq!(o.key.as_deref(), Some("岩男"));
    }
}
