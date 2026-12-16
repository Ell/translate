# translate

Translation overlay for Japanese games on Linux. It OCRs the text in the
game window and draws English on top of it. OCR and translation both run
on your own GPU.

![A visual novel dialogue box with English drawn over the Japanese lines](docs/images/translated.png)

The screenshots are a made-up test scene, not a real game.

## Features

- Translates Japanese to English as new lines show up. Vertical text
  works too, with the optional vertical model.
- Works on any game. It reads the screen and doesn't need patches or
  text hooks.
- OCR-only mode shows the Japanese it read instead of a translation.
- You can copy the text, or select part of it with the mouse.
- Subtitles for voiced lines, from the game's audio. Off by default.
- Dubbing through ElevenLabs, one voice per character. Works on English
  games too. Off by default and needs an API key.
- It doesn't save or log anything you read. See [Privacy](#privacy).

## Requirements

- Linux on x86-64, or Windows 10 or 11. Windows support is new. See
  [docs/windows.md](docs/windows.md).
- Hyprland, Sway, another wlroots compositor, or X11. GNOME, KDE and
  COSMIC work through XWayland. See [Desktop support](#desktop-support).
- An NVIDIA GPU with about 8 GB of VRAM free. A 4090 translates a line in
  110 to 190 ms. CPU works, but translation is slow on it.
- On Wayland: `slurp` and `wl-clipboard`.
- On Linux: cuDNN 9 for OCR on the GPU. Without it OCR runs on the CPU.
- A tray (waybar or a panel) if you want the tray icon.

## Install

Download a tarball from the
[releases page](https://github.com/Ell/translate/releases).

| Tarball | For | Needs at run time |
|---|---|---|
| `translate-<version>-cuda-fa2-x86_64-linux.tar.gz` | NVIDIA RTX 30xx and newer | NVIDIA driver, CUDA 13 runtime libraries, cuDNN 9 for GPU OCR |
| `translate-<version>-cpu-x86_64-linux.tar.gz` | any machine. OK for OCR only, slow for translation | nothing extra |

```sh
tar -xzf translate-*-x86_64-linux.tar.gz
cd translate-*-x86_64-linux
./install.sh        # installs to ~/.local/bin and adds desktop entries
```

The tarballs need a CPU with AVX2 and glibc 2.39 or newer (Ubuntu 24.04,
Fedora 40, current Arch). For an older GPU or a different CUDA version,
[build from source](docs/building.md).

## Setup

```sh
translate            # starts the daemon
translate settings   # opens the settings window
```

In the settings window, go to "Download model" and download MeikiOCR and
shisa-v2.1-qwen3-8B Q4_K_M. The translation model is about 5 GB on disk
and uses about 8 GB of VRAM. Click "Save and apply".

Then open your game and run:

```sh
translate select
```

Drag a box around the dialogue. Lines that show up in that box get
translated until you hide the overlay.

If you have 20 GB of VRAM free, Qwen3-30B-A3B translates better.

## Key binds

The overlay doesn't take keyboard focus, so bind the commands in your
window manager. Suggested binds:

| Key | Command | What it does |
|---|---|---|
| Super+T | `translate select` | pick the region to translate |
| Super+A | `translate auto` | find the dialogue box in the focused game |
| Super+Shift+T | `translate toggle` | show or hide the overlay |
| hold Super+Z | `translate peek on`, then `translate peek off` on release | show the original text |
| Super+C | `translate capture` | read the screen again |
| Super+Shift+C | `translate select-text` | turn mouse selection on or off |

Hyprland (`hyprland.lua`):

```lua
hl.on("hyprland.start", function() hl.exec_cmd("translate") end)
hl.bind("SUPER + T", hl.dsp.exec_cmd("translate select"))
hl.bind("SUPER + A", hl.dsp.exec_cmd("translate auto"))
hl.bind("SUPER + SHIFT + T", hl.dsp.exec_cmd("translate toggle"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek on"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek off"), { release = true })
```

Configs for Sway, river, labwc, Wayfire, niri, i3, bspwm, awesome,
Openbox, Xfce, dwm, Qtile, KDE and GNOME are in
[docs/desktops.md](docs/desktops.md). On Hyprland, `translate keys` shows
which commands you already have bound.

## Usage

### Moving and hiding it

Drag the frame's edges and corners to move or resize it. The frame is red
while it's translating.

`translate toggle` hides the overlay. Nothing is captured or translated
while it's hidden.

Running `translate select` on another monitor moves the overlay there.
`translate save-region` saves the current spot as the starting position.

The overlay pauses when you focus another window and resumes when you go
back to the game. Turn that off with `behavior.follow_focus = false`.

### Showing the Japanese

`translate peek` hides the English so you can see the original text.

`translate translation off` switches to OCR only. The boxes show the
Japanese as it was read, and the translation model is unloaded.

![The dialogue box with the Japanese text shown as read](docs/images/ocr-only.png)

### Copying text

`translate copy-jp` and `translate copy-en` copy everything that's shown.

`translate select-text` lets you select text with the mouse. Drag across
the text and it's copied when you let go. Double-click copies a word.
Triple-click copies the whole box.

![A translated line with three words selected](docs/images/select-text.png)

The boxes take your clicks while `select-text` is on, so the game won't
get them. Run the command again to turn it off. It's in the tray menu
too.

Copied text is marked sensitive. Clipboard managers skip it.

### Commands

```
translate                # start the daemon
translate select         # drag-select a region and translate it
translate auto           # find the dialogue box in the focused game
translate toggle         # show / hide the overlay
translate capture        # read the screen again
translate clear          # clear the translations
translate peek [on|off]         # hide the English
translate translation [on|off]  # off = OCR only
translate select-text [on|off]  # select text with the mouse
translate copy-jp        # copy the Japanese
translate copy-en        # copy the English
translate status --json  # one line of JSON for a status bar
translate dub [off|manual|auto|toggle]  # dubbing, off by default
translate read           # speak the current line once
translate forget         # clear the names, context and cache in memory
translate settings       # settings window, also downloads models
translate profile <name> # switch profile
translate reload         # reload config.toml
translate quit
translate help           # everything, including dev tools
```

### Waybar

`class` is the mode: active, peek, frame_only, hidden, paused or stopped.

```json
"custom/translate": {
  "exec": "translate status --json", "return-type": "json", "interval": 3,
  "on-click": "translate toggle", "on-click-right": "translate auto"
}
```

## Desktop support

| Desktop | Captures | Notes |
|---|---|---|
| Hyprland | the game window | everything works |
| Sway 1.12+ | the game window | no `translate keys` |
| river, labwc, Wayfire, niri, other wlroots | the screen under the overlay | no `auto`, no pause on focus change |
| X11, any window manager | the game window | no `translate keys` |
| GNOME, KDE Plasma, COSMIC on Wayland | the game window, if the game is an X11 client | runs through XWayland |
| Windows 10, 11 | the game window | new. No voice subtitles or dubbing |

I use Hyprland every day. X11 was tested on a bare X server. I haven't
run Sway or the other compositors for real yet. Setup for each one is in
[docs/desktops.md](docs/desktops.md). I tested Windows in a Windows 11
virtual machine and on a rented machine with an NVIDIA T4. I haven't
tried a real game or Windows 10. Windows setup is in
[docs/windows.md](docs/windows.md).

## Config

The config is `$XDG_CONFIG_HOME/translate/config.toml`. Edit it and run
`translate reload`, or use `translate settings`. If the file has an
error, the daemon uses the defaults and saves a copy as
`config.toml.bak`.

Profiles are separate config files in
`$XDG_CONFIG_HOME/translate/profiles/<name>.toml`. Switch with
`translate profile <name>`.

`[glossary]` maps a Japanese term to a fixed translation. It's per
profile and overrides the names the translator picks up by itself.

```toml
[glossary]
"魔王" = "Demon Lord"
```

Other settings you might want:

| Setting | What it does |
|---|---|
| `render.size_mode` | `"match"` starts at the game's text size and shrinks to fit the box. `"fixed"` starts at `render.text_size`. |
| `render.match_scale`, `min_text_size`, `max_text_size` | scale and limits for `"match"` |
| `ocr.language` | `"en"` or `"auto"` reads English with PaddleOCR PP-OCRv6 and skips translation |
| `ocr.rec_vertical_model_path` | the vertical text model. The MeikiOCR download sets it. It's an upstream beta and less accurate. |
| `translation.max_tokens` | cap for one request, 1024 by default. The real limit scales with the input. |

### Voice subtitles

Set `enabled = true` under `[audio]` to get subtitles for voiced lines.
It uses about 2 GB of VRAM. The audio goes through Silero VAD, then
anime-whisper, then the same translator. Subtitles show at the bottom of
the overlay.

`source` is part of the name of a PipeWire app or node, like the game's
executable. Leave it empty to use everything you hear.

### Dubbing

`translate dub auto` reads each new line out loud through ElevenLabs,
with a voice picked for the character. It needs an API key. It's off at
the start of every session, and nothing is sent while it's off. Setup
and what gets sent are in [docs/dubbing.md](docs/dubbing.md).

## What it's built on

OCR is MeikiOCR on ONNX Runtime. Translation runs a GGUF model in
mistral.rs. The default model is shisa-v2.1-qwen3-8B, a Qwen3 tuned for
Japanese. Other Qwen3 and Llama GGUFs work.

Repeated lines come from a cache. Character names and the last few lines
are kept as context so names stay the same.

## Privacy

- Nothing you translate is written to disk.
- The cache, the learned names and the context are in memory only.
  `translate forget`, switching profile or quitting clears them.
- Voice subtitles are transcribed in memory. Audio isn't recorded.
- Copied text is marked sensitive.
- The log only has counts and timings. It never has text, translations,
  window titles or window ids. It's at
  `$XDG_STATE_HOME/translate/translate.log` and is emptied on every
  start.
- Nothing leaves your machine unless you turn dubbing on.
- While dubbing is on, a cast file is saved that maps character names to
  voices. That's the only thing written about what you read.

## More docs

- [Setup for each desktop](docs/desktops.md)
- [Windows](docs/windows.md)
- [Building from source and making a release](docs/building.md)
- [Dubbing and the decision model](docs/dubbing.md)

## License

MIT.
