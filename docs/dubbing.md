# Voice dubbing

Dubbing reads each translated line aloud in a voice picked for the
character. It uses ElevenLabs, so it is the one feature that sends
anything off your machine, and it is off until you turn it on.

## Setup

Put an API key in `~/.config/translate/secrets.toml` (0600; the Settings
window can set it):

```toml
elevenlabs_api_key = "…"
elevenlabs_api_base = "https://api.elevenlabs.io"   # or a data-residency host
```

## Turning it on

Dubbing is **off at the start of every session**. You switch it on
yourself:

| Command | What it does |
|---|---|
| `translate dub manual` | speak only when you run `translate read` |
| `translate dub auto` | speak every new line |
| `translate dub off` | stop |

## What gets sent

- While dubbing is off, nothing is sent anywhere.
- While it is on, the dialogue text goes to ElevenLabs.
- ElevenLabs' zero-retention mode is enterprise-only, so each generated
  line is deleted from your ElevenLabs history right after it plays. A
  line spoken just before you switch off may remain.
- Consent is per game: if the overlay starts capturing a different app,
  dubbing switches itself off.
- ElevenLabs bills per character.

## Voices

- **Who is speaking** comes from the game's name plates. Japanese games
  use the translator's name memory; English games use `Name:` prefixes,
  plates and "…," said X patterns.
- **A new character** gets a voice matched to gender, age and tone, kept
  distinct from the rest of the cast. Gender comes from the decision
  model looking at the screenshot when that is set up, otherwise from the
  translation model; age and tone come from the translation model.
  Narration gets a narrator voice.
- **The cast** is saved per game in
  `~/.config/translate/casts/<game>.toml`, only while dubbing is on. Edit
  it in Settings → Character voices (voice dropdown, lock, preview).
- **Emotion:** with the decision model below, each line also gets an
  emotion: audio tags for `eleven_v3`, voice settings for the faster
  flash model.

## The decision model (optional, local)

A small local model that answers yes/no and pick-one questions the
translator is slow or bad at: the emotion of a line and a speaker's
gender for dubbing, whether a box is dialogue or a menu, and which
language an ambiguous game is in.

`[decide]` points at a download of `Cloudflare/clef-flash` (Apache-2.0,
~19 GB; quantized to Q4 on first load, ~4.5 GB VRAM, +0.9 GB with vision).
It runs on your GPU only, loads while dubbing is on (or a game's language
is undecided) and unloads when idle. Decisions take ~50 ms (text) to
~120 ms (screenshot).
