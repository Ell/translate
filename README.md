# translate

Reads the Japanese text in a game and draws the English over it. For
Linux. Everything runs on your own machine.

![A visual-novel dialogue box with English drawn over the two Japanese lines](docs/images/translated.png)

You drag a box around the game's dialogue once. From then on each new
line is read off the screen, translated by a language model on your GPU,
and shown in place of the Japanese. The game doesn't know it's there: the
overlay never takes keyboard focus, and clicks go through it.

<details>
<summary>The same frame without it</summary>

![The same dialogue box in Japanese](docs/images/game.png)

</details>

The screenshots show a test scene drawn for this README, not a real game.

## What it does

- Translates Japanese to English while you play. Horizontal text, and
  vertical text with the optional vertical model.
- Works with anything that draws text on screen. It reads pixels, so the
  game needs no patch, hook or plugin.
- Can show the Japanese as it was read instead of translating it, for
  reading along or looking words up.
- Lets you copy what is shown: all of it, or the part you select with the
  mouse.
- Can subtitle voiced lines from the game's audio.
- Can read lines aloud, with a voice for each character. This one uses a
  cloud service (ElevenLabs) and stays off until you turn it on.
- Reads English games too, if dubbing is all you want.
- Keeps nothing. No history, and no log of what you read. See
  [Privacy](#privacy).

## What you need

- Linux on x86-64. Hyprland, Sway, other wlroots compositors and X11 are
  supported directly. GNOME, KDE Plasma and COSMIC work through XWayland.
  See [Where it runs](#where-it-runs).
- An NVIDIA GPU with about 8 GB of VRAM free for the default model. On an
  RTX 4090 a line takes 110–190 ms and three lines about 250 ms. It also
  runs on the CPU, where reading the text is fine but translating is slow.
- On Hyprland, Sway and other wlroots compositors: `slurp` to select the
  region and `wl-clipboard` to copy. X11 and XWayland need neither.
- cuDNN 9 if you want OCR on the GPU. Without it OCR runs on the CPU.
- Optional: something that shows tray icons (waybar, a desktop panel).

## Install

Get a tarball from the
[releases page](https://github.com/Ell/translate/releases). They are
built for CPUs with AVX2 (Haswell, Zen and newer) and glibc 2.39 or newer
(Ubuntu 24.04, Fedora 40, current Arch).

| Tarball | For | Needs at run time |
|---|---|---|
| `translate-<version>-cuda-fa2-x86_64-linux.tar.gz` | NVIDIA RTX 30xx and newer | NVIDIA driver, the CUDA 13 runtime libraries, cuDNN 9 for GPU OCR |
| `translate-<version>-cpu-x86_64-linux.tar.gz` | any machine; fine for OCR only, slow for translation | nothing extra |

```sh
tar -xzf translate-*-x86_64-linux.tar.gz
cd translate-*-x86_64-linux
./install.sh        # into ~/.local/bin, plus desktop entries
```

For an older GPU, another CUDA version, or a build tuned to your CPU,
[build from source](docs/building.md).

## First run

1. Start it and open the settings window:

   ```sh
   translate
   translate settings
   ```

2. Under "Download model", get **MeikiOCR** and **shisa-v2.1-qwen3-8B
   Q4_K_M** (about 5 GB on disk, 8 GB of VRAM in use), then click "Save
   and apply". With 20 GB of VRAM to spare, Qwen3-30B-A3B translates
   better.

3. With the game on screen:

   ```sh
   translate select
   ```

   Drag a box around the dialogue. English replaces the Japanese from
   then on.

## Keys

The overlay never takes keyboard focus, so the keys keep going to the
game. You drive `translate` with global key binds in your window manager.
A good starting set:

| Key (suggestion) | Command | What it does |
|---|---|---|
| Super+T | `translate select` | drag out the region to translate |
| Super+A | `translate auto` | find the focused game's dialogue box by itself |
| Super+Shift+T | `translate toggle` | show or hide the overlay |
| hold Super+Z | `translate peek on`, and `translate peek off` on release | look at the original |
| Super+C | `translate capture` | read the screen again now |
| Super+Shift+C | `translate select-text` | make the shown text selectable with the mouse |

On Hyprland (`hyprland.lua`):

```lua
hl.on("hyprland.start", function() hl.exec_cmd("translate") end)
hl.bind("SUPER + T", hl.dsp.exec_cmd("translate select"))
hl.bind("SUPER + A", hl.dsp.exec_cmd("translate auto"))
hl.bind("SUPER + SHIFT + T", hl.dsp.exec_cmd("translate toggle"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek on"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek off"), { release = true })
```

Sway, river, labwc, Wayfire, niri, i3, bspwm, awesome, Openbox, Xfce, dwm,
Qtile, KDE and GNOME are in [docs/desktops.md](docs/desktops.md). On
Hyprland, `translate keys` lists the binds you already have and suggests
free keys for the rest.

## Using it

### The overlay

The frame marks the region being read, red while it is translating.
Drag its edges and corners to move or resize it.

- `translate toggle` hides and restores it. While hidden, nothing is
  captured, read or translated.
- `translate select` or `translate set-region` on another monitor moves
  the overlay there. `translate save-region` makes the current position,
  monitor included, the one it starts at.
- When you switch to another window the overlay pauses, and it resumes
  when the game has focus again (`behavior.follow_focus`, on by default).

### Seeing the Japanese

`translate peek` hides the English so you can see the original
underneath. Bound to a held key it works like a peephole.

`translate translation off` switches to OCR only. The boxes then show the
Japanese as it was read, and the translation model is unloaded:

![The dialogue box with the Japanese text shown as read](docs/images/ocr-only.png)

### Copying text

`translate copy-jp` and `translate copy-en` copy everything shown.

`translate select-text` makes the shown text selectable. Drag across it,
and that part is copied when you let go. Double-click copies a word,
triple-click the whole box.

![A translated line with three words selected](docs/images/select-text.png)

While `select-text` is on, the boxes take your clicks instead of the
game, so switch it off again when you're done (the same command, or the
tray menu). For a hold key, bind the press to `translate select-text on`
and the release to `translate select-text off`.

Copied text is marked sensitive, so clipboard managers skip it.

### Commands

```
translate                # start the daemon
translate select         # drag-select a region and translate it
translate auto           # find the focused game's dialogue box by itself
translate toggle         # show / hide the overlay
translate capture        # read the screen again now
translate clear          # clear the translations
translate peek [on|off]         # hide the English to see the original
translate translation [on|off]  # off = OCR only
translate select-text [on|off]  # select and copy with the mouse
translate copy-jp        # copy the shown Japanese
translate copy-en        # copy the shown English
translate status --json  # one JSON line, for a status bar
translate dub [off|manual|auto|toggle]  # voice dubbing, off by default
translate read           # speak the current line once
translate forget         # wipe the in-memory names, context and cache
translate settings       # settings window, also downloads models
translate profile <name> # switch to a saved profile
translate reload         # re-read config.toml
translate quit
translate help           # the full list, including dev tools
```

Commands that need the overlay start the daemon if it isn't running.
`quit`, `hide` and `clear` do nothing when it isn't.

### Status bar

`translate status --json` prints one line that waybar can show. `class`
is the mode: active, peek, frame_only, hidden, paused or stopped.

```json
"custom/translate": {
  "exec": "translate status --json", "return-type": "json", "interval": 3,
  "on-click": "translate toggle", "on-click-right": "translate auto"
}
```

## Where it runs

| Desktop | Reads | Notes |
|---|---|---|
| Hyprland | the game window | everything works |
| Sway 1.12+ | the game window | everything except `translate keys` |
| river, labwc, Wayfire, niri, other wlroots | the screen under the overlay | no `auto`, no pausing on focus change |
| X11, any window manager | the game window | everything except `translate keys` |
| GNOME, KDE Plasma, COSMIC (Wayland) | the game window, if it is an X11 client | runs through XWayland |

Hyprland is what gets used every day. X11 has been tested on a bare X
server. Sway and the rest have not been run on the real thing yet.
[docs/desktops.md](docs/desktops.md) has the setup for each, what was
tested, and the tray.

## Settings

Use `translate settings`, or edit
`$XDG_CONFIG_HOME/translate/config.toml` (written with defaults on first
run) and run `translate reload`. If the file doesn't parse, the daemon
runs on defaults and keeps a copy as `config.toml.bak`.

Things worth knowing about:

- **Profiles** are whole configs in
  `$XDG_CONFIG_HOME/translate/profiles/<name>.toml`, one per game if you
  like. `translate profile <name>` switches.
- **`[glossary]`** pins Japanese terms to fixed English, such as
  `"魔王" = "Demon Lord"` or a character's name. It is per profile and
  wins over the names the translator learns by itself.
- **Text size** starts at the size of the game's own text and shrinks to
  fit the box (`render.size_mode = "match"`, scaled by `match_scale`
  within `min_text_size`..`max_text_size`). `"fixed"` starts at
  `text_size` instead.
- **Vertical text** needs `ocr.rec_vertical_model_path`, which the
  MeikiOCR download sets. That model is an upstream beta and less
  accurate than the horizontal one.
- **English games:** `ocr.language = "en"` or `"auto"` reads English with
  PaddleOCR PP-OCRv6 and skips translation.
- **`translation.max_tokens`** caps one request (default 1024). The real
  limit scales with the length of the input.

### Voice subtitles

`[audio]` adds subtitles for voiced lines. It is off by default and uses
about 2 GB of VRAM. The game's audio goes through Silero VAD and
anime-whisper (a Whisper model tuned on visual-novel voices), then
through the same translator, and shows at the bottom of the overlay.
`source` picks a PipeWire app or node by part of its name, for example
the game's executable. Empty means everything you hear.

### Voice dubbing

`translate dub auto` reads each new line aloud in a voice chosen for the
character, through ElevenLabs. It needs an API key, it is off at the
start of every session, and while it is off nothing is sent anywhere.
[docs/dubbing.md](docs/dubbing.md) covers setup, voices, and exactly what
is sent.

## How it works

MeikiOCR finds and reads the text. It runs in ONNX Runtime, on the GPU
when CUDA and cuDNN are there. A GGUF model run by mistral.rs then
translates it. The default is shisa-v2.1-qwen3-8b, a Qwen3 tuned for
Japanese, and any Qwen3 or Llama-family GGUF works. Lines it has already
seen come from an in-memory cache. Character names and the last few
lines are kept in memory as context, so names stay consistent.

## Privacy

- Nothing you translate is stored. There is no history.
- The translation cache, the learned character names and the recent
  lines used as context live in memory only. `translate forget`, a
  profile switch or quitting wipes them.
- Voice subtitles are transcribed in memory and never recorded.
- Copied text is marked sensitive, so clipboard managers skip it.
- The log (`$XDG_STATE_HOME/translate/translate.log`, emptied on every
  start) holds counts and timings only. Never the text, the
  translations, or window titles and ids.
- Nothing leaves the machine, with one exception: dubbing, if you turn it
  on.
- Nothing about what you read is written to disk, with one exception:
  while dubbing is on, a cast file that maps character names to voices.

## More

- [Setup for each desktop](docs/desktops.md)
- [Building from source, and making a release](docs/building.md)
- [Voice dubbing and the decision model](docs/dubbing.md)

## License

MIT.
