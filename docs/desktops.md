# Setup by desktop

How to start `translate` and bind its keys on each desktop, and what
works where. The short version is in the [README](../README.md#keys).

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

## What has been tested

- **Hyprland 0.56:** daily use.
- **X11:** a bare X server, with gameplay video and simulated mouse input.
- **XWayland mode and the generic `wayland` backend:** against Hyprland,
  with the backend forced.
- **Sway:** written against Sway's IPC documentation and unit-tested on
  sample data. Not yet run on a real Sway.
- **Everything else on this page:** not run at all.
- **`select-text`:** tested on X11 only so far.

Reports are welcome.

## Start it and bind keys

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
| Super+Shift+C | `translate select-text` | make the shown text selectable with the mouse (toggle) |

## Hyprland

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

## Sway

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

## river, labwc, Wayfire, niri and other wlroots compositors

These have layer-shell and screencopy but no window list the daemon can
read, so it reads the *screen* under the overlay rather than the game
window. Its own boxes would be in that picture, so they come off the
screen for the moment of each shot: a short blink, and only when the
screen has changed. Differences from the full backends:

- Set `behavior.poll_interval_ms` (e.g. `1500`) to have the screen checked
  on a timer; with the default `0` it is read when you run `translate
  select` / `capture` / `show`.
- `translate auto` and `behavior.follow_focus` need a window list and
  don't work.
- Changes hidden behind a fully opaque box can't be seen: keep some
  transparency in `render.background_color` (the default has).
- While `select-text` is on the screen isn't read, so the text doesn't
  follow the game until you switch it off.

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

## X11 (i3, bspwm, awesome, Openbox, Xfce, dwm, Qtile, ...)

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

## GNOME, KDE Plasma, COSMIC (Wayland sessions)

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

## Tray

The tray icon is a StatusNotifierItem. It shows in waybar's `tray`
module (the usual choice on Hyprland, Sway, river, labwc, Wayfire,
niri), swaybar, KDE Plasma, Xfce's panel (Status Tray plugin),
lxqt-panel and COSMIC's panel. GNOME needs the "AppIndicator and
KStatusNotifierItem Support" extension. i3bar and polybar only speak the
old XEmbed protocol: bridge with `snixembed`. Everything the tray does is
also a command, so it is optional.
