//! Per-line emotion → how it's asked for, per model.
//!
//! Eleven v3/v4 models take inline audio tags as performance direction
//! ("Audio tags work with Eleven v4 and Eleven v3"; tags go before the
//! words they affect). Older models (flash/turbo v2.5, multilingual v2)
//! would read a tag aloud, so they never get one: instead voice_settings
//! shift a little (lower stability = broader emotional range; speed
//! nudged around the configured speed) and whispers/shouts get a playback
//! gain. `style` stays 0 there: anything else costs latency.

use serde_json::{Value, json};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Emotion {
    #[default]
    Neutral,
    Happy,
    Sad,
    Angry,
    Surprised,
    Whisper,
    Shout,
}

impl Emotion {
    /// The decision model's labels; anything else is neutral.
    pub fn parse(s: Option<&str>) -> Self {
        match s.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("happy") => Self::Happy,
            Some("sad") => Self::Sad,
            Some("angry") => Self::Angry,
            Some("surprised") => Self::Surprised,
            Some("whisper") => Self::Whisper,
            Some("shout") => Self::Shout,
            _ => Self::Neutral,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Happy => "happy",
            Self::Sad => "sad",
            Self::Angry => "angry",
            Self::Surprised => "surprised",
            Self::Whisper => "whisper",
            Self::Shout => "shout",
        }
    }

    /// Audio tag for v3/v4 models (vocabulary from the ElevenLabs audio
    /// tag guides; tags are free-form, these are their listed forms).
    fn tag(self) -> Option<&'static str> {
        match self {
            Self::Neutral => None,
            Self::Happy => Some("[happily]"),
            Self::Sad => Some("[sad]"),
            Self::Angry => Some("[angry]"),
            Self::Surprised => Some("[surprised]"),
            Self::Whisper => Some("[whispers]"),
            Self::Shout => Some("[shouts]"),
        }
    }

    /// (stability, speed factor, playback gain) for models without tags.
    /// Defaults are stability 0.5, speed 1.0; kept close to them.
    fn settings(self) -> (f32, f32, f32) {
        match self {
            Self::Neutral => (0.5, 1.0, 1.0),
            Self::Happy => (0.4, 1.03, 1.0),
            Self::Sad => (0.45, 0.93, 1.0),
            Self::Angry => (0.35, 1.04, 1.05),
            Self::Surprised => (0.35, 1.05, 1.0),
            Self::Whisper => (0.6, 0.95, 0.6),
            Self::Shout => (0.3, 1.05, 1.15),
        }
    }
}

/// v3/v4 read audio tags as direction; every other model speaks them.
pub fn takes_tags(model_id: &str) -> bool {
    model_id.starts_with("eleven_v3") || model_id.starts_with("eleven_v4")
}

/// What one request sends: the text, voice_settings (None = the voice's
/// stored settings) and the playback gain on top of the volume.
pub struct Delivery {
    pub text: String,
    pub voice_settings: Option<Value>,
    pub gain: f32,
}

pub fn delivery(model_id: &str, emotion: Emotion, speed: f32, text: &str) -> Delivery {
    let speed_only = |s: f32| ((s - 1.0).abs() > 0.005).then(|| json!({ "speed": s }));
    if takes_tags(model_id) {
        let text = match emotion.tag() {
            Some(tag) => format!("{tag} {text}"),
            None => text.to_string(),
        };
        return Delivery { text, voice_settings: speed_only(speed), gain: 1.0 };
    }
    if emotion == Emotion::Neutral {
        return Delivery { text: text.to_string(), voice_settings: speed_only(speed), gain: 1.0 };
    }
    let (stability, factor, gain) = emotion.settings();
    let speed = (speed * factor).clamp(0.7, 1.2);
    Delivery {
        text: text.to_string(),
        voice_settings: Some(json!({
            "stability": stability,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": true,
            "speed": (speed * 100.0).round() / 100.0,
        })),
        gain,
    }
}
