# Voice dubbing

Dubbing reads each translated line out loud, in a voice picked for the
character. It uses ElevenLabs. It's the only feature that sends anything
off your machine, and it's off until you turn it on.

## Setup

Put an API key in `~/.config/translate/secrets.toml`, mode 0600. The
Settings window can set it too.

```toml
elevenlabs_api_key = "..."
elevenlabs_api_base = "https://api.elevenlabs.io"   # or a data-residency host
```

## Turning it on

Dubbing is off at the start of every session. Turn it on with one of
these:

| Command | What it does |
|---|---|
| `translate dub manual` | speak only when you run `translate read` |
| `translate dub auto` | speak every new line |
| `translate dub off` | stop |

## What gets sent

- The dialogue text goes to ElevenLabs while dubbing is on. Nothing is
  sent while it's off.
- Each generated line is deleted from your ElevenLabs history right after
  it plays, because zero retention is only for enterprise accounts. A
  line spoken right before you switch off may stay in the history.
- Dubbing turns itself off if the overlay starts capturing a different
  app. Turn it on again for the new game.
- ElevenLabs bills per character.

## Voices

- The speaker comes from the game's name plates. Japanese games use the
  translator's name memory. English games use `Name:` prefixes, plates
  and `"...," said X` patterns.
- A new character gets a voice matched to gender, age and tone, and
  different from the rest of the cast. Gender comes from the decision
  model looking at the screenshot if that's set up, otherwise from the
  translation model. Age and tone come from the translation model.
- Narration gets a narrator voice.
- The cast is saved per game in `~/.config/translate/casts/<game>.toml`,
  only while dubbing is on. Edit it in Settings > Character voices, which
  has a voice dropdown, a lock and a preview.
- With the decision model below, each line also gets an emotion. That's
  audio tags on `eleven_v3` and voice settings on the faster flash model.

## The decision model (optional, local)

This is a small local model for yes/no and pick-one questions the
translator is slow or bad at. It picks the emotion of a line and a
speaker's gender for dubbing. It also decides whether a box is dialogue
or a menu, and which language a game is in when that's unclear.

`[decide]` points at a download of `Cloudflare/clef-flash`, which is
Apache-2.0 and about 19 GB. On first load it's quantized to Q4, and then
uses about 4.5 GB of VRAM, or 0.9 GB more with vision.

It only runs on your GPU. It loads while dubbing is on or a game's
language is undecided, and unloads when idle. A decision takes about
50 ms for text and about 120 ms for a screenshot.
