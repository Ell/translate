//! Built-in ElevenLabs voices: the default ("premade") voices any account
//! can use without voices_read. No network here.
//!
//! ElevenLabs is replacing its original default voices with a new set
//! (help center "What are Default voices?", 2026): the originals only
//! exist for accounts created before March 2026 and expire after
//! 2026-12-31. Both sets are listed, new ones first; the originals drop
//! out of the catalog after the cut-off, and a line whose voice turns out
//! to be gone is re-tried with its official replacement (`counterpart`).
//! Every id below was checked against the live API (the voice resolves);
//! names follow the API's voice_name where it was returned, else the help
//! center's replacement table. Gender/age/accent for the new voices are
//! not published as labels: they follow the name, the official
//! descriptor and the voice each one replaces (approximate).

use super::VoiceInfo;

/// (id, name, gender, age, accent, description)
type Entry = (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str);

/// The new default voices (kept indefinitely).
const CURRENT: &[Entry] = &[
    ("gOupLcAkjEnguROwi4oS", "Darian", "male", "middle_aged", "american", "warm, grounded storyteller; natural, confident baritone"),
    ("OZ0L6eISlOejga3XjDFt", "Talia", "female", "young", "american", "warm, soft guide; caring, relaxed"),
    ("WQP7cQUF5aAS6Axh5yaa", "Elara", "female", "young", "american", "crisp pro narrator; bright, polished, clear"),
    ("jSuBIjxMKhqIfb0wCK1F", "Baxter", "male", "young", "australian", "dry, calm Aussie"),
    ("6WwXjDDEMyNmFG95zycZ", "Eldrin", "male", "middle_aged", "british", "crisp British baritone"),
    ("dvbL7qkNGZY1IqPGZAjM", "Elowen", "female", "young", "american", "upbeat, modern narrator"),
    ("10NkTYmU7tSz3Kkl3Lex", "Kaelen", "male", "young", "american", "amateur warrior; fierce, earnest"),
    ("ktkP7Nsj67dw2zcplQYt", "Lawrence", "male", "young", "american", "bright and informative; energetic"),
    ("BFd5oBc2DDna33pSi4Gf", "Alicia", "female", "middle_aged", "", "polished global anchor; clear, composed"),
    ("QtY3JBOUKEB5xzrRfOKc", "Maisie", "female", "middle_aged", "american", "friendly, casual neighbor; warm"),
    ("7QN34D2r3hCNwbOYIeK0", "Warren", "male", "young", "american", "effortless and cool; relaxed"),
    ("g7LVvkPWALzPxOQbF6OE", "Jade", "female", "young", "american", "neutral and natural; bright"),
    ("l7kNoIfnJKPg7779LI2t", "Eddie", "male", "middle_aged", "american", "natural and helpful; smooth, comforting"),
    ("AaOhDHYJ1XLZk74lXhdE", "Caleb", "male", "middle_aged", "american", "trusted guide; down-to-earth"),
    ("8dEUmyPMdDdK91vboYih", "Sawyer", "male", "middle_aged", "american", "midnight storyteller; deep, resonant"),
    ("fnYMz3F5gMEDGMWcH1ex", "Finley", "male", "middle_aged", "", "articulate anchor; steady broadcaster"),
    ("22N9cF8z0o7y23njdyaY", "Florence", "female", "middle_aged", "", "atmospheric storyteller; velvety"),
    ("FrS6cKLB1wg4WYgPa9GW", "Wyatt", "male", "old", "american", "seasoned mentor; wise, mature"),
];

/// The original default voices (accounts created before March 2026;
/// gone after 2026-12-31), with the replacement ElevenLabs suggests.
/// Callum's replacement (Kellan) has no confirmed id, so it has none.
const LEGACY: &[(Entry, Option<&str>)] = &[
    (("CwhRBWXzGAHq8TQ4Fs17", "Roger", "male", "middle_aged", "american", "laid-back, casual, resonant"), Some("gOupLcAkjEnguROwi4oS")),
    (("EXAVITQu4vr4xnSDxMaL", "Sarah", "female", "young", "american", "mature, reassuring, confident"), Some("OZ0L6eISlOejga3XjDFt")),
    (("FGY2WhTYpPnrIDTdsKH5", "Laura", "female", "young", "american", "enthusiastic, quirky"), Some("WQP7cQUF5aAS6Axh5yaa")),
    (("IKne3meq5aSn9XLyUdCD", "Charlie", "male", "young", "australian", "deep, confident, energetic"), Some("jSuBIjxMKhqIfb0wCK1F")),
    (("JBFqnCBsd6RMkjVDRZzb", "George", "male", "middle_aged", "british", "warm, captivating storyteller"), Some("6WwXjDDEMyNmFG95zycZ")),
    (("N2lVS1w4EtoT3dr4eOWO", "Callum", "male", "middle_aged", "transatlantic", "husky trickster"), None),
    (("SAz9YHcvj6GT2YYXdXww", "River", "neutral", "middle_aged", "american", "relaxed, neutral, informative"), Some("dvbL7qkNGZY1IqPGZAjM")),
    (("SOYHLrjzK2X1ezoPC6cr", "Harry", "male", "young", "american", "fierce warrior; animated"), Some("10NkTYmU7tSz3Kkl3Lex")),
    (("TX3LPaxmHKxFdv7VOQHJ", "Liam", "male", "young", "american", "energetic, social"), Some("ktkP7Nsj67dw2zcplQYt")),
    (("Xb7hH8MSUJpSbSDYk0k2", "Alice", "female", "middle_aged", "british", "clear, engaging educator"), Some("BFd5oBc2DDna33pSi4Gf")),
    (("XrExE9yKIg1WjnnlVkGX", "Matilda", "female", "middle_aged", "american", "knowledgeable, professional"), Some("QtY3JBOUKEB5xzrRfOKc")),
    (("bIHbv24MWmeRgasZH58o", "Will", "male", "young", "american", "relaxed optimist"), Some("7QN34D2r3hCNwbOYIeK0")),
    (("cgSgspJ2msm6clMCkdW9", "Jessica", "female", "young", "american", "playful, bright, warm"), Some("g7LVvkPWALzPxOQbF6OE")),
    (("cjVigY5qzO86Huf0OWal", "Eric", "male", "middle_aged", "american", "smooth, trustworthy"), Some("l7kNoIfnJKPg7779LI2t")),
    (("iP95p4xoKVk53GoZ742B", "Chris", "male", "middle_aged", "american", "charming, down-to-earth"), Some("AaOhDHYJ1XLZk74lXhdE")),
    (("nPczCjzI2devNBz1zQrb", "Brian", "male", "middle_aged", "american", "deep, resonant, comforting"), Some("8dEUmyPMdDdK91vboYih")),
    (("onwK4e9ZLuTAKqWW03F9", "Daniel", "male", "middle_aged", "british", "steady broadcaster"), Some("fnYMz3F5gMEDGMWcH1ex")),
    (("pFZP5JQG7iQjIQuC4Bku", "Lily", "female", "middle_aged", "british", "velvety actress"), Some("22N9cF8z0o7y23njdyaY")),
    (("pqHfZKP75CvOlQylNhV4", "Bill", "male", "old", "american", "wise, mature, balanced"), Some("FrS6cKLB1wg4WYgPa9GW")),
];

/// 2027-01-01T00:00:00Z: the original default voices are gone.
const LEGACY_END_UNIX: u64 = 1_798_761_600;

fn legacy_listed() -> bool {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .is_ok_and(|d| d.as_secs() < LEGACY_END_UNIX)
}

fn info(e: &Entry, legacy: bool) -> VoiceInfo {
    let (id, name, gender, age, accent, description) = *e;
    VoiceInfo {
        id: id.to_string(),
        name: name.to_string(),
        gender: gender.to_string(),
        age: age.to_string(),
        accent: accent.to_string(),
        description: if legacy {
            format!("{description} (original default voice, retired after 2026-12-31)")
        } else {
            description.to_string()
        },
        builtin: true,
    }
}

pub(super) fn builtin() -> Vec<VoiceInfo> {
    let mut v: Vec<VoiceInfo> = CURRENT.iter().map(|e| info(e, false)).collect();
    if legacy_listed() {
        v.extend(LEGACY.iter().map(|(e, _)| info(e, true)));
    }
    v
}

/// The other half of an original ↔ replacement pair, for a voice that
/// isn't available to this account (or no longer exists).
pub(super) fn counterpart(id: &str) -> Option<&'static str> {
    LEGACY.iter().find_map(|((old, ..), new)| match *new {
        Some(new) if *old == id => Some(new),
        Some(new) if new == id => Some(*old),
        _ => None,
    })
}

/// A default voice for lines without a known speaker.
pub(super) const DEFAULT_NARRATOR: &str = "gOupLcAkjEnguROwi4oS";
