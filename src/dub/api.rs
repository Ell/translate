//! ElevenLabs HTTP calls. Each one passes the session gate first
//! (`super::gate`). Errors are short and never contain the API key, the
//! spoken text or server-echoed request fields: only status codes and the
//! API's machine-readable status word.

use std::time::Duration;

use anyhow::Result;
use reqwest::header::{HeaderMap, HeaderValue};
use serde::Deserialize;

use super::{VoiceInfo, gate};

/// Time to response headers (the first audio follows right after).
pub const HEADERS_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest silence between audio chunks before giving up.
pub const CHUNK_TIMEOUT: Duration = Duration::from_secs(10);
const LIST_TIMEOUT: Duration = Duration::from_secs(15);

pub fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .pool_idle_timeout(Duration::from_secs(60))
        .user_agent(concat!("translate/", env!("CARGO_PKG_VERSION")))
        .build()?)
}

/// What went wrong with a request, already safe to show.
#[derive(Debug)]
pub struct ApiError {
    pub kind: Kind,
    pub msg: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// This voice isn't usable by this account (missing, retired, plan).
    Voice,
    /// Key rejected / lacks a permission / out of credits: retrying the
    /// same key soon won't help.
    Account,
    /// Network, timeouts, rate limits, server errors.
    Other,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for ApiError {}

pub fn other(msg: impl Into<String>) -> ApiError {
    ApiError { kind: Kind::Other, msg: msg.into() }
}

/// reqwest errors without the URL (it holds the voice id and host).
pub fn net_error(e: &reqwest::Error) -> ApiError {
    let what = if e.is_timeout() {
        "timed out"
    } else if e.is_connect() {
        "can't connect"
    } else if e.is_body() || e.is_decode() {
        "connection dropped"
    } else {
        "network error"
    };
    other(format!("ElevenLabs request failed: {what}"))
}

fn key_header(key: &str) -> Result<HeaderValue, ApiError> {
    let mut v = HeaderValue::from_str(key.trim())
        .map_err(|_| ApiError { kind: Kind::Account, msg: "ElevenLabs API key has invalid characters".into() })?;
    v.set_sensitive(true);
    Ok(v)
}

/// Maps an error response. Only the status word (a lowercase token) and a
/// permission name are taken from the body, never free text.
pub fn http_error(status: u16, body: &[u8]) -> ApiError {
    #[derive(Deserialize, Default)]
    struct Detail {
        #[serde(default)]
        status: String,
        #[serde(default)]
        code: String,
        #[serde(default)]
        message: String,
    }
    #[derive(Deserialize)]
    struct Body {
        detail: Detail,
    }
    let d = serde_json::from_slice::<Body>(body).map(|b| b.detail).unwrap_or_default();
    let token = |s: &str| {
        (!s.is_empty() && s.len() <= 48 && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'_' || b.is_ascii_digit()))
            .then(|| s.to_string())
    };
    let word = token(&d.status).or_else(|| token(&d.code)).unwrap_or_default();
    let voice_related = word.contains("voice") || d.message.to_ascii_lowercase().contains("voice");
    // "401 invalid_api_key", or just "401" without a status word.
    let code = if word.is_empty() { status.to_string() } else { format!("{status} {word}") };
    let (kind, msg) = match (status, word.as_str()) {
        (_, "quota_exceeded") => (Kind::Account, "ElevenLabs quota exceeded (out of credits)".to_string()),
        (_, "missing_permissions") => {
            let perm = d
                .message
                .split("permission ")
                .nth(1)
                .and_then(|r| r.split_whitespace().next())
                .and_then(token)
                .unwrap_or_else(|| "a required".into());
            (Kind::Account, format!("ElevenLabs API key lacks the {perm} permission"))
        }
        (401, _) => (Kind::Account, format!("ElevenLabs rejected the API key ({code})")),
        (404, _) | (_, "voice_not_found") => (Kind::Voice, "voice not available to this ElevenLabs account".to_string()),
        (400 | 402 | 403, _) if voice_related => {
            (Kind::Voice, format!("voice not usable with this ElevenLabs account ({code})"))
        }
        (_, "model_not_found") => (Kind::Other, "unknown ElevenLabs model (check dub.model_id)".to_string()),
        (402, _) => (Kind::Account, format!("ElevenLabs plan doesn't allow this request ({code})")),
        (429, _) => (Kind::Other, format!("ElevenLabs is busy or rate-limited ({code})")),
        (s, _) if s >= 500 => (Kind::Other, format!("ElevenLabs server error ({s})")),
        _ => (Kind::Other, format!("ElevenLabs request failed ({code})")),
    };
    ApiError { kind, msg }
}

/// Starts a streaming TTS request (raw PCM s16le 24 kHz mono). Returns
/// once the response headers are in; the caller reads the body.
pub async fn tts_stream(
    client: &reqwest::Client,
    base: &str,
    key: &str,
    voice_id: &str,
    model_id: &str,
    voice_settings: Option<serde_json::Value>,
    text: &str,
) -> Result<reqwest::Response, ApiError> {
    gate().map_err(|e| other(e.to_string()))?;
    let mut body = serde_json::json!({ "text": text, "model_id": model_id });
    // None = the voice's stored settings.
    if let Some(vs) = voice_settings {
        body["voice_settings"] = vs;
    }
    // The text is always English (translations / English games); the
    // v2.5 models accept a language hint, which keeps short lines and
    // romanized names from drifting into another language.
    if model_id.ends_with("_v2_5") {
        body["language_code"] = "en".into();
    }
    // enable_logging=false asks for zero retention. The API accepts it
    // from any key but only honours it on enterprise plans; elsewhere the
    // line still lands in the account's history (see delete_history).
    let url = format!(
        "{base}/v1/text-to-speech/{voice_id}/stream?output_format=pcm_{}&enable_logging=false",
        super::player::SAMPLE_RATE
    );
    let req = client
        .post(url)
        .header("xi-api-key", key_header(key)?)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send();
    let resp = match tokio::time::timeout(HEADERS_TIMEOUT, req).await {
        Err(_) => return Err(other("ElevenLabs request failed: timed out")),
        Ok(Err(e)) => return Err(net_error(&e)),
        Ok(Ok(r)) => r,
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let body = tokio::time::timeout(CHUNK_TIMEOUT, resp.bytes()).await.ok().and_then(|b| b.ok());
        return Err(http_error(status, body.as_deref().unwrap_or_default()));
    }
    Ok(resp)
}

pub fn header_u64(h: &HeaderMap, name: &str) -> Option<u64> {
    h.get(name)?.to_str().ok()?.trim().parse().ok()
}

/// History item ids are short alphanumeric tokens; anything else is ignored.
pub fn history_item_id(h: &HeaderMap) -> Option<String> {
    let v = h.get("history-item-id")?.to_str().ok()?.trim();
    (!v.is_empty() && v.len() <= 64 && v.bytes().all(|b| b.is_ascii_alphanumeric())).then(|| v.to_string())
}

pub enum Deleted {
    Done,
    /// Not there (yet): generation may still be finishing.
    NotFound,
    /// The key can't delete history: stop trying for this key.
    Denied,
    Failed,
}

/// Removes one generated line from the account's speech history.
pub async fn delete_history(client: &reqwest::Client, base: &str, key: &str, id: &str) -> Deleted {
    if gate().is_err() {
        return Deleted::Failed;
    }
    let Ok(k) = key_header(key) else { return Deleted::Denied };
    let req = client.delete(format!("{base}/v1/history/{id}")).header("xi-api-key", k).send();
    match tokio::time::timeout(LIST_TIMEOUT, req).await {
        Ok(Ok(r)) if r.status().is_success() => Deleted::Done,
        Ok(Ok(r)) => match r.status().as_u16() {
            400 | 404 => Deleted::NotFound,
            401 | 403 => Deleted::Denied,
            _ => Deleted::Failed,
        },
        _ => Deleted::Failed,
    }
}

/// The account's own voices (clones, designed and saved library voices):
/// `GET /v2/voices?voice_type=non-default`, a few pages at most.
pub async fn account_voices(client: &reqwest::Client, base: &str, key: &str) -> Result<Vec<VoiceInfo>, ApiError> {
    #[derive(Deserialize)]
    struct Page {
        #[serde(default)]
        voices: Vec<Voice>,
        #[serde(default)]
        has_more: bool,
        #[serde(default)]
        next_page_token: Option<String>,
    }
    #[derive(Deserialize)]
    struct Voice {
        voice_id: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        labels: std::collections::HashMap<String, String>,
    }
    let mut out = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..5 {
        gate().map_err(|e| other(e.to_string()))?;
        let mut req = client
            .get(format!("{base}/v2/voices"))
            .header("xi-api-key", key_header(key)?)
            .query(&[("page_size", "100"), ("voice_type", "non-default"), ("include_total_count", "false")]);
        if let Some(t) = &token {
            req = req.query(&[("next_page_token", t.as_str())]);
        }
        let resp = match tokio::time::timeout(LIST_TIMEOUT, req.send()).await {
            Err(_) => return Err(other("ElevenLabs voice list: timed out")),
            Ok(Err(e)) => return Err(net_error(&e)),
            Ok(Ok(r)) => r,
        };
        let status = resp.status().as_u16();
        let body = match tokio::time::timeout(LIST_TIMEOUT, resp.bytes()).await {
            Ok(Ok(b)) => b,
            Ok(Err(e)) => return Err(net_error(&e)),
            Err(_) => return Err(other("ElevenLabs voice list: timed out")),
        };
        if status != 200 {
            return Err(http_error(status, &body));
        }
        let page: Page = serde_json::from_slice(&body).map_err(|_| other("ElevenLabs voice list: unexpected reply"))?;
        for v in page.voices {
            if v.voice_id.is_empty() || !v.voice_id.bytes().all(|b| b.is_ascii_alphanumeric()) {
                continue;
            }
            let full = v.name.unwrap_or_default();
            let (name, tagline) = match full.split_once(" - ") {
                Some((n, t)) => (n.trim().to_string(), t.trim().to_string()),
                None => (full.trim().to_string(), String::new()),
            };
            let label = |k: &str| v.labels.get(k).map(|s| s.trim().to_ascii_lowercase()).unwrap_or_default();
            let gender = match label("gender").as_str() {
                g @ ("male" | "female" | "neutral") => g.to_string(),
                "non-binary" | "nonbinary" | "non_binary" => "neutral".into(),
                _ => String::new(),
            };
            let age = match label("age").replace('-', "_").replace(' ', "_").as_str() {
                a @ ("young" | "middle_aged" | "old") => a.to_string(),
                _ => String::new(),
            };
            let mut description: Vec<String> = Vec::new();
            for part in [tagline, label("descriptive"), label("use_case").replace('_', " ")] {
                if !part.is_empty() {
                    description.push(part);
                }
            }
            if description.is_empty() {
                if let Some(d) = v.description.filter(|d| !d.trim().is_empty()) {
                    description.push(d.trim().chars().take(160).collect());
                }
            }
            out.push(VoiceInfo {
                id: v.voice_id,
                name: if name.is_empty() { "Voice".into() } else { name },
                gender,
                age,
                accent: label("accent"),
                description: description.join("; "),
                builtin: false,
            });
        }
        match page.next_page_token.filter(|t| page.has_more && !t.is_empty()) {
            Some(t) => token = Some(t),
            None => break,
        }
    }
    Ok(out)
}
