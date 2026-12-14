# translate

Wayland-native Japanese game text overlay. Drag-select any region of a
running game, OCR runs locally, a local LLM translates it, English
appears in-place over the source text.

Built for Hyprland / wlroots compositors; X11 sessions (any window
manager) are supported too. All inference is on-device —
no network at runtime, except optional voice dubbing (ElevenLabs), which
is off in every session until you switch it on.

- **OCR:** MeikiOCR (D-FINE detector + per-character recognizers, ONNX,
  on the GPU via ONNX Runtime CUDA). Horizontal text, plus vertical
  (tategaki) columns with the optional beta vertical recognizer.
- **MT:** any Qwen3 / Llama-family GGUF via mistral.rs. Default:
  shisa-v2.1-qwen3-8b (Japanese-tuned Qwen3-8B, ~5 GB) — light enough to
  run alongside normal desktop use.
- **English games:** `ocr.language = "en"` (or `"auto"`) uses PaddleOCR
  PP-OCRv6 instead, skips translation, and can dub the English text.
- **Dubbing (optional, cloud):** ElevenLabs voices per character, with a
  per-game cast that builds itself as characters appear.
- **Smart decisions (optional, local):** Cloudflare's open-weight
  Clef-flash decision model on your GPU — line emotion and speaker gender
  for dubbing, dialogue-vs-menu, and the language of ambiguous games.
- **GPU:** NVIDIA via CUDA. CPU also works but is much slower.

## Requirements

- Linux + a wlroots compositor with `wlr-layer-shell` and
  `wlr-screencopy` (Hyprland; Sway should work). Per-window realtime
  capture additionally needs `ext-image-copy-capture-v1` +
  `ext-foreign-toplevel-list-v1` (Hyprland 0.5x+); otherwise it falls
  back to polling the composited output.
- *or* an X11 session, any window manager (see [X11](#x11)).
- On Wayland: `slurp` (for `translate select`) and `wl-clipboard` (for
  `copy-jp` / `copy-en`). X11 needs neither.
- An SNI tray host — waybar `tray`, ironbar, hyprpanel — *optional*
- For GPU inference: NVIDIA driver + CUDA toolkit (`nvcc` on PATH)
- For Rust build: stable `cargo` (1.85+ for edition 2024)

Optional speedup: cuDNN.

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

## X11

Started in a session with `DISPLAY` set and no `WAYLAND_DISPLAY`, the
daemon uses its X11 backend. No compositing manager is needed and none
gets in the way: the overlay is an override-redirect window cut (SHAPE
extension) to exactly what it draws, so the game shows everywhere else.

- Windows, focus and monitors come from EWMH and RandR, so any window
  manager works (and none at all, too).
- The game window is captured by itself (Composite), so the overlay and
  other windows on top of it never end up in the OCR input.
- `translate select` has a built-in rubber band (drag; right click or any
  key cancels). The clipboard is served by the daemon itself and goes
  away when it quits.
- Only the frame's border takes clicks: drag the top edge to move it,
  the other edges and the corners to resize. Translation boxes are
  click-through, and opaque (the box colour's alpha is ignored).
- Bind the commands (`translate select`, `toggle`, ...) in your window
  manager or hotkey daemon.

## Commands

```
translate                # start the daemon (re-registers the tray if running)
translate select         # drag-select a region, OCR + translate it
translate auto           # find the focused game's dialogue box by itself
translate toggle         # show / hide overlay
translate capture        # force a fresh capture + translate
translate clear          # clear translations
translate peek [on|off]  # hide the English to see the original (hold bind)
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
drive it with Hyprland binds or the CLI (`toggle`, `capture`, `frame`,
`clear`, `hide`, `select`). Drag the frame's edges and corners to move or
resize it. It follows the region across monitors: `select`/`set-region`
on another monitor moves the overlay there. `save-region` remembers the
monitor too (`overlay.initial_output`), so the next start opens there.
With `behavior.follow_focus` (default on) the overlay pauses while you're
in another window and resumes instantly when the game is focused again.

Example Hyprland (Lua) binds:

```lua
hl.bind("SUPER + T", hl.dsp.exec_cmd("translate select"))
hl.bind("SUPER + A", hl.dsp.exec_cmd("translate auto"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek on"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek off"), { release = true })
hl.bind("SUPER + SHIFT + J", hl.dsp.exec_cmd("translate copy-jp"))
hl.bind("SUPER + SHIFT + K", hl.dsp.exec_cmd("translate copy-en"))
hl.bind("SUPER + SHIFT + R", hl.dsp.exec_cmd("translate read"))
hl.bind("SUPER + ALT + D", hl.dsp.exec_cmd("translate dub toggle"))
```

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

## License

MIT.
