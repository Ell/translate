# Windows

The Windows build is new. I tested it in two places:

- A Windows 11 virtual machine with no GPU. The overlay, window capture
  with both capture methods, OCR, the hotkeys, the tray, the settings
  window, copying and 150% display scaling worked there.
- A rented Windows Server 2025 machine with an NVIDIA T4, over Remote
  Desktop. The CPU build and the CUDA build both worked there, with OCR
  and translation on the GPU.

I haven't tried it with a real game, with more than one monitor, or on
Windows 10.

## Install

There are two zips:

| Zip | For | Needs at run time |
|---|---|---|
| `translate-<version>-cuda-x86_64-windows.zip` | NVIDIA RTX 20xx and newer | an NVIDIA driver for CUDA 13.0 or newer |
| `translate-<version>-cpu-x86_64-windows.zip` | any machine. OK for OCR only, slow for translation | nothing extra |

When a release has them, download one from the
[releases page](https://github.com/Ell/translate/releases) and unzip it
anywhere. Until then, build it yourself (see
[building.md](building.md#windows)). Both need 64-bit Windows 10 or 11
and a CPU with AVX2.

They also need the Visual C++ runtime DLLs. A zip built with
`dist-windows.ps1` has them next to `translate.exe`. A zip
built on Linux has them only if it was built with `VCRT_DIR` (see
[building.md](building.md#cross-build-from-linux)). Without them,
Windows shows an error that `VCRUNTIME140.dll` or `MSVCP140_1.dll` was
not found, and the terminal prints nothing. Install the Microsoft Visual
C++ Redistributable for x64 from
<https://aka.ms/vs/17/release/vc_redist.x64.exe> in that case.

The exe isn't signed. When you start it from Explorer after downloading
it, SmartScreen shows a warning first.

`translate.exe` is a console program. Run it from PowerShell or Windows
Terminal. To type `translate` instead of the full path, add the folder to
your `PATH`.

### The CUDA zip

The CUDA zip needs an NVIDIA driver that supports CUDA 13.0 or newer.
`nvidia-smi` shows the CUDA version at the top right.

You don't need to install the CUDA toolkit or cuDNN. The zip has
NVIDIA's CUDA and cuDNN DLLs next to `translate.exe`.
`NVIDIA-DLLS.txt` in the zip lists them and links to their licenses.
The DLLs make the zip large. It's about 1.1 GB and unpacks to about
1.7 GB.

I ran this zip on the T4 machine with nothing from NVIDIA on the `PATH`.
OCR and translation ran on the GPU. Every CUDA and cuDNN DLL was loaded
from the zip's folder.

On the T4 the model loaded in 5 to 37 seconds. A line took 0.8 to 1.5
seconds to translate, at about 20 tokens a second. OCR and the model
together used 7.3 GB of VRAM. An OCR pass took 55 to 75 ms while the
text changed often. After a few seconds without a pass the GPU went
idle, and the next pass took up to 300 ms.

## First run

```powershell
cd <the unzipped folder>
.\translate.exe settings
```

On the Models page, download MeikiOCR and shisa-v2.1-qwen3-8B Q4_K_M.
Finished downloads fill in the model paths. Click Save.

Then open your game and run:

```powershell
.\translate.exe select
```

This starts translate in the background if it isn't running yet. Drag a
box around the dialogue. Esc or a right click cancels.

`translate` with no command also starts it, but it then stays in that
console window and stops when you close the window.

## Start it on your desktop

Start translate from a terminal on your own desktop. A program started
over SSH can't draw on the screen, so `translate` won't start there.
Other commands go to the translate running on the desktop, if you're
logged in there. If none is running, they say so and do nothing.

## Hotkeys

translate registers these with Windows while it runs:

| Keys | Command | What it does |
|---|---|---|
| Ctrl+Alt+T | `translate select` | pick the region to translate |
| Ctrl+Alt+A | `translate auto` | find the dialogue box in the focused game |
| Ctrl+Alt+Shift+T | `translate toggle` | show or hide the overlay |
| hold Ctrl+Alt+Z | `translate peek on`, then `translate peek off` on release | show the original text |
| Ctrl+Alt+C | `translate capture` | read the screen again |
| Ctrl+Alt+Shift+C | `translate copy-en` | copy the English |

Change them on the Overview page of the settings window, or under
`[hotkeys]` in `config.toml`. Each one is a combination like
`Ctrl+Alt+T`. An empty one means no key. The other commands, like
`copy-jp` and `select-text`, have no key by default. `enabled = false`
turns them all off. `translate keys` lists them.

If another program already has a combination, Windows won't give it to
translate. On some keyboard layouts Ctrl+Alt works as AltGr, and
Ctrl+Alt plus a key types a character. translate doesn't take a Ctrl+Alt
key that types a character on your layout, so you can still type it. The
Overview page of the settings window lists the keys that don't work.
`translate keys` lists them too while translate runs. Pick a different
combination for those.

## Tray

The tray icon is in the notification area. Windows may hide it behind
the ^ arrow at first. Click the icon for the menu. It has the same
entries as on Linux.

## Files

| What | Where |
|---|---|
| Settings | `%APPDATA%\translate\config\config.toml` |
| Profiles | `%APPDATA%\translate\config\profiles\` |
| Log | `%LOCALAPPDATA%\translate\data\translate.log` |

The Advanced page of the settings window shows these paths and opens
their folders. Models stay where you saved them from the settings
window.

## Sizes and positions

Positions and sizes in the config and on the command line are screen
pixels. Display scaling isn't applied to them. `set-region` takes a
position on the whole desktop, across all monitors. `initial_x` and
`initial_y` in the config are relative to the monitor in
`initial_output`, which is a name like `DISPLAY1`.

## What doesn't work yet

- Games in exclusive fullscreen. The overlay can't be drawn over them.
  Use borderless or windowed mode.
- See-through boxes. Translation boxes are opaque on Windows, whatever
  the alpha in `render.background_color` says.
- Windows may draw a yellow border around the game window while
  translate captures it. Windows Server 2025 did. Windows 11 didn't.
- Voice subtitles and dubbing.
- `translate status` doesn't show VRAM use.
- FlashAttention. The CUDA zip is built without it.

With the CPU zip, one OCR pass over a region of about 1100x220 took
about 0.1 s on 6 cores. I haven't
measured CPU translation on Windows. On Linux the CPU build takes
seconds per line, and OCR alone (`translate translation off`) is quick.

Building it yourself is in [building.md](building.md#windows).
