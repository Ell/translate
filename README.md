# translate

Japanese game text overlay for Linux. Drag-select any region of a running
game, OCR runs locally, a local LLM translates it, English appears
in-place over the source text.

Runs on Hyprland, Sway and other wlroots compositors, on X11 with any
window manager, and through XWayland on GNOME, KDE Plasma and COSMIC (see
[Setup by desktop](#setup-by-desktop)). All inference is on-device — no
network at runtime, except optional voice dubbing (ElevenLabs), which is
off in every session until you switch it on.

- **OCR:** MeikiOCR (D-FINE detector + per-character recognizers, ONNX,
  on the GPU via ONNX Runtime CUDA). Horizontal text, plus vertical
  (tategaki) columns with the optional beta vertical recognizer.
- **MT:** any Qwen3 / Llama-family GGUF via mistral.rs. Default:
  shisa-v2.1-qwen3-8b (Japanese-tuned Qwen3-8B, ~5 GB) — light enough to
  run alongside normal desktop use.
- **English games:** `ocr.language = "en"` (or `"auto"`) uses PaddleOCR
  PP-OCRv6 instead, skips translation, and can dub the English text.
- **OCR only:** `translate translation off` (or `[translation] enabled =
  false`) shows the Japanese as read instead of translating it, for
  copying or reading along; the LLM isn't loaded.
- **Dubbing (optional, cloud):** ElevenLabs voices per character, with a
  per-game cast that builds itself as characters appear.
- **Smart decisions (optional, local):** Cloudflare's open-weight
  Clef-flash decision model on your GPU — line emotion and speaker gender
  for dubbing, dialogue-vs-menu, and the language of ambiguous games.
- **GPU:** NVIDIA via CUDA. CPU also works but is much slower.

## Requirements

- Linux with one of the desktops in [Setup by desktop](#setup-by-desktop).
- On Wayland compositors with their own backend (Hyprland, Sway, other
  wlroots): `slurp` (for `translate select`) and `wl-clipboard` (for
  `copy-jp` / `copy-en`). X11 and XWayland mode need neither.
- A tray host for the tray icon — *optional* (see [Tray](#tray)).
- For GPU inference: NVIDIA driver + CUDA toolkit (`nvcc` on PATH)
- For Rust build: stable `cargo` (1.85+ for edition 2024)

OCR on the GPU additionally needs cuDNN 9 at run time (ONNX Runtime's
CUDA provider loads it); without it OCR runs on the CPU.

## Install from a release

Release tarballs are built for x86-64 CPUs with AVX2 (Haswell / Zen and
newer) and glibc 2.39+ (Ubuntu 24.04, Fedora 40, current Arch):

| Tarball | For | Needs at run time |
|---|---|---|
| `translate-<version>-cpu-x86_64-linux.tar.gz` | any machine; fine for OCR-only use, slow for translation | nothing extra |
| `translate-<version>-cuda-fa2-x86_64-linux.tar.gz` | NVIDIA RTX 30xx and newer | NVIDIA driver, the CUDA 13 runtime libraries, cuDNN 9 for GPU OCR |

```sh
tar -xzf translate-*-x86_64-linux.tar.gz
cd translate-*-x86_64-linux
./install.sh        # into ~/.local/bin, plus desktop entries
```

Other GPUs, other CUDA versions, or a build tuned to your CPU: build from
source, below. `packaging/dist.sh cpu|cuda|cuda-fa2` makes the same
tarballs locally; see [Releasing](#releasing).

## Build & install

The fastest setup is **CUDA**. On a 4090 with shisa-v2.1-qwen3-8b Q4_K_M a
dialog line translates in ~110–190 ms and three lines in ~250 ms;
identical lines are served from an in-memory cache.

mistral.rs 0.9.4 comes from git (crates.io stops at 0.8.1), with candle
from the same git rev (the Whisper ASR shares it). A cold CUDA build
compiles a few hundred kernels and takes ~70 min; `install.sh` sets
`CUDAFORGE_THREADS=3` so the parallel nvcc runs (~3 GB RAM each) don't
swap a 32 GB machine. With a GCC newer than CUDA supports, point nvcc at
an older host compiler via `NVCC_CCBIN` (e.g. `/usr/bin/g++-15`).

### CUDA + FlashAttention 2 (default, fastest)

```sh
# 1. Install the CUDA toolkit so nvcc is available.
#    Arch:   sudo pacman -S cuda
#    Ubuntu: sudo apt install nvidia-cuda-toolkit
#    Fedora: sudo dnf install cuda-toolkit
#
# 2. Make sure nvcc is on PATH:
which nvcc || export PATH=/opt/cuda/bin:$PATH

# 3. Build + install. Default is `--features flash-attn`, which pulls
#    in CUDA + FlashAttention 2 and sets RUSTFLAGS=-C target-cpu=native.
./install.sh
```

That installs the binary at `~/.cargo/bin/translate`, plus desktop
entries ("Translate" with Select / Auto-detect / Show-hide / Settings /
Quit actions, and "Translate Settings") in `~/.local/share/applications`. Add
`~/.cargo/bin` to your shell `PATH` if it isn't already.

FA2 works on **Ampere, Ada, Hopper** (RTX 30xx / 40xx / 50xx, A100, H100).
On older cards drop down to plain CUDA — see below.

### CUDA only (no FA2 — for Pascal/Turing GPUs)

```sh
./install.sh --features cuda
```

### Avoid: cuDNN

mistral.rs 0.8 has a device-mismatch bug in GGUF inference when cuDNN is
enabled. Don't use `--features cudnn` until that's fixed upstream.

### CPU-only

```sh
./install.sh --no-default-features
```

LLM inference on CPU is feasible for 7B/8B models on a recent x86 chip
with AVX-512; expect ~10–20× slower than GPU.

## First run

```sh
translate          # starts the daemon
translate settings # download the models from the "Download model" section
```

Pick **MeikiOCR** and **shisa-v2.1-qwen3-8B Q4_K_M** (~5 GB on disk, ~8 GB
VRAM in use). If you have VRAM to spare and want the best quality,
Qwen3-30B-A3B is faster per token but needs ~20 GB. Click "Save and
apply".

Then:

```sh
translate select   # drag-select a region over your game
```

Translations replace the JP text in-place.

## Setup by desktop

The daemon picks a backend from the session it starts in:

| Desktop | Backend | Capture | What works |
|---|---|---|---|
| Hyprland | `hyprland` | the game window itself | everything |
| Sway 1.12+ | `sway` | the game window itself | everything except shortcut detection |
| river, labwc, Wayfire, niri, other wlroots | `wayland` | the screen under the overlay | overlay, select, capture; no `auto`, no follow-focus |
| X11, any window manager | `x11` | the game window itself | everything except shortcut detection |
| GNOME, KDE Plasma, COSMIC (Wayland) | `x11` through XWayland | the game window, if it is an X11 client | as X11, for X11 games |

`translate test-platform` prints the backend in use, the monitors and the
focused window's geometry. `TRANSLATE_BACKEND=hyprland|sway|wayland|x11`
overrides the choice (set it for the daemon *and* for the commands you
bind).

**Tested:** Hyprland 0.56 (daily use); X11 on a bare X server with a real
gameplay video and synthetic input; XWayland mode and the generic
`wayland` backend against Hyprland with the backend forced. The Sway
backend is written against Sway's IPC documentation and unit-tested on
sample data, but has not been run on Sway yet; the other desktops below
have not been run at all. Reports are welcome.

Every desktop needs the same two things: start `translate` once at login,
and bind keys to the commands. The overlay never takes keyboard focus, so
these have to be *global* binds in the window manager or a hotkey daemon.
A good starting set:

| Key (suggestion) | Command | |
|---|---|---|
| Super+T | `translate select` | drag out the region to translate |
| Super+A | `translate auto` | find the focused game's dialogue box |
| Super+Shift+T | `translate toggle` | show / hide |
| hold Super+Z | `translate peek on` on press, `translate peek off` on release | look at the original; where release binds don't exist, bind `translate peek` (toggle) |
| Super+C | `translate capture` | read the screen again now |

### Hyprland

Full support (0.5x with `ext-image-copy-capture` for per-window capture;
older versions fall back to reading the screen). `hyprland.lua`:

```lua
hl.on("hyprland.start", function() hl.exec_cmd("translate") end)
hl.bind("SUPER + T", hl.dsp.exec_cmd("translate select"))
hl.bind("SUPER + A", hl.dsp.exec_cmd("translate auto"))
hl.bind("SUPER + SHIFT + T", hl.dsp.exec_cmd("translate toggle"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek on"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek off"), { release = true })
hl.bind("SUPER + SHIFT + J", hl.dsp.exec_cmd("translate copy-jp"))
hl.bind("SUPER + SHIFT + K", hl.dsp.exec_cmd("translate copy-en"))
hl.bind("SUPER + SHIFT + R", hl.dsp.exec_cmd("translate read"))
hl.bind("SUPER + ALT + D", hl.dsp.exec_cmd("translate dub toggle"))
```

Classic `hyprland.conf`: `exec-once = translate`, `bind = SUPER, T, exec,
translate select`, `bindr = SUPER, Z, exec, translate peek off`.
`translate keys` lists the binds it finds in your Hyprland config and
suggests free keys for the rest.

### Sway

Needs Sway 1.12 for per-window capture (1.11 and older read the screen
instead, like the generic backend below). `~/.config/sway/config`:

```
exec translate
bindsym $mod+t exec translate select
bindsym $mod+a exec translate auto
bindsym $mod+Shift+t exec translate toggle
bindsym --no-repeat $mod+z exec translate peek on
bindsym --release $mod+z exec translate peek off
```

### river, labwc, Wayfire, niri and other wlroots compositors

These have layer-shell and screencopy but no window list the daemon can
read, so it reads the *screen* under the overlay rather than the game
window. Its own boxes would be in that picture, so they come off the
screen for the moment of each shot — a short blink, and only when the
screen has changed. Differences from the full backends:

- Set `behavior.poll_interval_ms` (e.g. `1500`) to have the screen checked
  on a timer; with the default `0` it is read when you run `translate
  select` / `capture` / `show`.
- `translate auto` and `behavior.follow_focus` need a window list and
  don't work.
- Changes hidden behind a fully opaque box can't be seen: keep some
  transparency in `render.background_color` (the default has).

Binds:

```sh
# river-classic / river 0.3 (~/.config/river/init); river 0.4+ keeps the
# init file for autostart, binds belong to your window manager
riverctl spawn translate
riverctl map normal Super T spawn 'translate select'
riverctl map normal Super+Shift T spawn 'translate toggle'
riverctl map normal Super Z spawn 'translate peek on'
riverctl map -release normal Super Z spawn 'translate peek off'
```

```xml
<!-- labwc: ~/.config/labwc/rc.xml (and `translate &` in ~/.config/labwc/autostart) -->
<keybind key="W-t"><action name="Execute" command="translate select"/></keybind>
<keybind key="W-S-t"><action name="Execute" command="translate toggle"/></keybind>
<keybind key="W-z"><action name="Execute" command="translate peek"/></keybind>
```

```ini
# Wayfire: ~/.config/wayfire.ini (plugins: autostart command)
[autostart]
translate = translate
[command]
binding_tl_select = <super> KEY_T
command_tl_select = translate select
binding_tl_toggle = <super> <shift> KEY_T
command_tl_toggle = translate toggle
binding_tl_peek = <super> KEY_Z
command_tl_peek = translate peek on
release_binding_tl_unpeek = <super> KEY_Z
command_tl_unpeek = translate peek off
```

```kdl
// niri: ~/.config/niri/config.kdl
spawn-at-startup "translate"
binds {
    Mod+T repeat=false { spawn "translate" "select"; }
    Mod+Shift+T { spawn "translate" "toggle"; }
    Mod+Z { spawn "translate" "peek"; }
}
```

### X11 (i3, bspwm, awesome, Openbox, Xfce, dwm, Qtile, ...)

Windows, focus and monitors come from EWMH and RandR, so any window
manager works. The game window is captured by itself (Composite): the
overlay and windows on top of it never end up in the OCR input.

- The overlay is an override-redirect window cut (SHAPE extension) to
  exactly what it draws, so it works with or without a compositing
  manager. With one (picom, xfwm4's, KWin, Mutter) the boxes are also
  see-through as configured; without one they are opaque.
- Only the frame's border takes clicks: drag the top edge to move it, the
  other edges and the corners to resize. Boxes are click-through.
- `translate select` has a built-in rubber band (drag; right click or any
  key cancels). The clipboard is served by the daemon itself and goes
  away when it quits.
- picom draws shadows around shaped windows; exclude the overlay:
  `rules = ({ match = "class_g = 'translate-overlay'"; shadow = false; fade = false; blur-background = false; });`
  (picom v12+; older: `shadow-exclude = [ "class_g = 'translate-overlay'" ];`).

```
# i3: ~/.config/i3/config
exec --no-startup-id translate
bindsym $mod+t exec --no-startup-id translate select
bindsym $mod+Shift+t exec --no-startup-id translate toggle
bindsym $mod+z exec --no-startup-id translate peek on
bindsym --release $mod+z exec --no-startup-id translate peek off
```

```
# bspwm: `translate &` in bspwmrc, binds in ~/.config/sxhkd/sxhkdrc
super + t
    translate select
super + shift + t
    translate toggle
super + z
    translate peek on
@super + z
    translate peek off
```

```lua
-- awesome: rc.lua (globalkeys); awful.spawn.once("translate") to start it
awful.key({ modkey }, "t", function() awful.spawn("translate select") end),
awful.key({ modkey, "Shift" }, "t", function() awful.spawn("translate toggle") end),
awful.key({ modkey }, "z", function() awful.spawn("translate peek on") end,
                           function() awful.spawn("translate peek off") end),
```

```xml
<!-- Openbox: rc.xml <keyboard> (and `translate &` in ~/.config/openbox/autostart) -->
<keybind key="W-t"><action name="Execute"><command>translate select</command></action></keybind>
<keybind key="W-S-t"><action name="Execute"><command>translate toggle</command></action></keybind>
<keybind key="W-z"><action name="Execute"><command>translate peek</command></action></keybind>
```

```sh
# Xfce: Settings → Keyboard → Application Shortcuts, or:
xfconf-query -c xfce4-keyboard-shortcuts -p '/commands/custom/<Super>t' -n -t string -s 'translate select'
# start at login: Settings → Session and Startup → Application Autostart
```

```c
/* dwm: config.h */
static const char *tlselect[] = { "translate", "select", NULL };
static const char *tltoggle[] = { "translate", "toggle", NULL };
	{ MODKEY,           XK_t, spawn, {.v = tlselect } },
	{ MODKEY|ShiftMask, XK_t, spawn, {.v = tltoggle } },
```

```python
# Qtile: config.py
Key([mod], "t", lazy.spawn("translate select")),
Key([mod, "shift"], "t", lazy.spawn("translate toggle")),
Key([mod], "z", lazy.spawn("translate peek")),
```

Holding a key repeats it on X11, and some setups report that as release +
press pairs; `peek on` / `peek off` are safe to repeat.

### GNOME, KDE Plasma, COSMIC (Wayland sessions)

These compositors don't offer what the native Wayland backends need
(GNOME: no layer-shell; KDE and COSMIC: no screencopy), so the daemon
runs its X11 backend through XWayland. It says so in the log.

- It can read **X11 game windows only**. Wine/Proton games are X11
  clients unless you turned the Wayland driver on; for native games force
  X11 (`SDL_VIDEODRIVER=x11`, `QT_QPA_PLATFORM=xcb`). A native Wayland
  window is invisible to it.
- The overlay is an X11 window above everything (including fullscreen),
  see-through, click-through except the frame border.
- `translate select` covers the screen with a see-through window for the
  drag; right click cancels.
- Positions and sizes are in XWayland's own pixels. At 100% display
  scale that is the same as everywhere else; fractional or 2x scaling
  has not been tested here, and how X pixels relate to the screen then
  depends on the desktop (KDE: "Apply scaling themselves" for legacy
  X11 apps is the setting that keeps them 1:1).
- If you can log into the X11 session of the same desktop instead, that
  is the better-trodden path.

KDE: System Settings → Keyboard → Shortcuts → Add New → Command or
Script, one entry per command; System Settings → Autostart → Add →
`translate`. No release binds: use `translate peek`.

GNOME:

```sh
P=/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/translate-select/
gsettings set org.gnome.settings-daemon.plugins.media-keys custom-keybindings "['$P']"
S=org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:$P
gsettings set $S name 'Translate select'
gsettings set $S command 'translate select'
gsettings set $S binding '<Super>t'
```

(one path per command; list them all in `custom-keybindings`). Autostart:
a `translate.desktop` in `~/.config/autostart`, or GNOME Tweaks → Startup
Applications.

### Tray

The tray icon is a StatusNotifierItem. It shows in waybar's `tray`
module (the usual choice on Hyprland, Sway, river, labwc, Wayfire,
niri), swaybar, KDE Plasma, Xfce's panel (Status Tray plugin),
lxqt-panel and COSMIC's panel. GNOME needs the "AppIndicator and
KStatusNotifierItem Support" extension. i3bar and polybar only speak the
old XEmbed protocol: bridge with `snixembed`. Everything the tray does is
also a command, so it is optional.

## Commands

```
translate                # start the daemon (re-registers the tray if running)
translate select         # drag-select a region, OCR + translate it
translate auto           # find the focused game's dialogue box by itself
translate toggle         # show / hide overlay
translate capture        # force a fresh capture + translate
translate clear          # clear translations
translate peek [on|off]  # hide the English to see the original (hold bind)
translate translation [on|off]  # off = OCR only: show the text as read
translate copy-jp        # copy the shown Japanese / English to the
translate copy-en        #   clipboard (marked sensitive)
translate status --json  # one JSON line, also a waybar custom module
translate dub [off|manual|auto|toggle]  # voice dubbing for this session (off by default)
translate read           # speak the current line once (dub manual/auto)
translate forget         # wipe the in-memory name/context/translation memory
translate settings       # config UI (also for downloading models)
translate profile <name> # switch to a saved profile
translate reload         # re-read config.toml
translate quit
translate help           # full list, including dev tools
```

Only commands that need the overlay (select, show, toggle, frame,
capture, set-region, profile, ensure-tray) start the daemon; `quit`,
`hide` and `clear` are no-ops when it isn't running. Hiding the overlay
stops capture, OCR and translation entirely.

The overlay never takes keyboard focus, so keys keep going to the game;
drive it with your window manager's key binds or the CLI (`toggle`,
`capture`, `frame`, `clear`, `hide`, `select`). Drag the frame's edges and
corners to move or resize it. It follows the region across monitors: `select`/`set-region`
on another monitor moves the overlay there. `save-region` remembers the
monitor too (`overlay.initial_output`), so the next start opens there.
With `behavior.follow_focus` (default on) the overlay pauses while you're
in another window and resumes instantly when the game is focused again.

Waybar module (`class` is the mode: active, peek, frame_only, hidden,
paused, stopped):

```json
"custom/translate": {
  "exec": "translate status --json", "return-type": "json", "interval": 3,
  "on-click": "translate toggle", "on-click-right": "translate auto"
}
```

## Config

`$XDG_CONFIG_HOME/translate/config.toml` (defaults written on first
run). Edit it directly or use the settings UI. Profiles in
`$XDG_CONFIG_HOME/translate/profiles/<name>.toml`. If the file fails to
parse, the daemon runs on defaults and keeps a copy as `config.toml.bak`.
`translation.max_tokens` is a per-request cap (default 1024); the actual
limit scales with the input length. `ocr.rec_vertical_model_path` enables
vertical-text recognition (the MeikiOCR download preset fetches it); the
vertical model is upstream beta and less accurate than the horizontal one.

`[glossary]` maps Japanese terms to fixed English (`"魔王" = "Demon Lord"`,
character names); it's per profile and beats the learned name memory.
Translations start at the size of the game's own text (`render.size_mode =
"match"`, scaled by `match_scale` within `min_text_size`..`max_text_size`;
`"fixed"` starts at `text_size`) and shrink to fit their box.

`[audio]` adds subtitles for voiced lines (off by default; ~2 GB VRAM):
game audio → Silero VAD (`vad_model_path`) → anime-whisper, a Whisper
fine-tuned on visual-novel voice (`asr_model_path`, a Hugging Face model
directory) → the same translator, shown at the bottom of the overlay.
`source` picks a PipeWire app/node by name substring (e.g. the game's
executable); empty records everything you hear.

## Voice dubbing (ElevenLabs)

Put an API key in `~/.config/translate/secrets.toml` (0600; the Settings
window can set it):

```toml
elevenlabs_api_key = "…"
elevenlabs_api_base = "https://api.elevenlabs.io"   # or a data-residency host
```

Dubbing is **off at the start of every session** and only switched on
explicitly: `translate dub manual` (speak only when you run `translate
read`) or `translate dub auto` (speak every new line); `translate dub off`
stops it. While off, nothing is sent anywhere. While on, the dialogue
text is sent to ElevenLabs. Their zero-retention mode is enterprise-only,
so each generated line is deleted from your ElevenLabs history right
after it plays (a line spoken just before switching off may remain).
Consent is per game: if the overlay starts capturing a different app,
dubbing switches itself off.

Voices: speakers come from name plates (Japanese games via the
translator's name memory, English games via `Name:` / plate / "…," said X
heuristics). A new character gets a voice matched to gender (decision
model from the screenshot, else the LLM), age and tone from the LLM, kept
distinct from the rest of the cast; narration gets a narrator voice. The
cast is saved per game in `~/.config/translate/casts/<game>.toml` — only
while dubbing is on — and can be edited in Settings → Character voices
(voice dropdown, lock, preview). With the decision model, each line also
gets an emotion (audio tags for `eleven_v3`, voice settings for the
faster flash model). Credits: ElevenLabs bills per character.

## Smart decisions (local)

`[decide]` points at a download of `Cloudflare/clef-flash` (Apache-2.0,
~19 GB; quantized to Q4 on first load, ~4.5 GB VRAM, +0.9 GB with vision).
It runs on your GPU only, loads while dubbing is on (or a game's language
is undecided) and unloads when idle. Decisions take ~50 ms (text) to
~120 ms (screenshot).

mistral.rs CUDA graphs are disabled by default (`MISTRALRS_CUDA_GRAPHS=0`):
graph capture conflicts with ONNX Runtime's OCR on the same GPU and
crashes the daemon; decode is ~15–25% slower without them.

## Privacy

Nothing you translate is stored: there is no history; the translation
memory, learned character names and the last few lines of context used
for consistency live in memory only (wiped by `translate forget`, a
profile switch, or quitting); voice subtitles are transcribed in memory
and never recorded; copied text is marked sensitive so clipboard
managers skip it; and the daemon log
(`$XDG_STATE_HOME/translate/translate.log`, truncated on every start)
contains only counts and timings — never OCR text, translations, or
window titles/ids. The one exception to "nothing leaves the machine" is
opt-in dubbing (above); the one exception to "nothing is stored" is a
dubbing cast file (character names → voices), written only while
dubbing is on.

## Releasing

A release has two tarballs, built in two places:

1. Set the version in `Cargo.toml`, commit, and push a `v<version>` tag.
   The Release workflow on GitHub builds the CPU tarball and creates a
   **draft** release with it.
2. With that tag checked out, run `packaging/release-cuda.sh v<version>`.
   It builds the CUDA tarball in a container (Docker; no CUDA toolkit
   needed on the host) and adds it to the draft.
3. Check the draft and publish it.

The CUDA tarball is built locally because its GPU kernels need more
memory and time than GitHub's hosted runners have. The container is the
same Ubuntu 24.04 the CPU tarball is built on, so both need the same
glibc. The first build takes about 80 minutes; the compiled kernels are
kept in `~/.cache/translate-release` and reused until mistral.rs, the CUDA
image or the targeted GPU generation changes, so later builds take 13
minutes at most. `packaging/release-cuda.sh --no-upload` builds the
working tree without touching GitHub.

## License

MIT.
