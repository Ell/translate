# Setup by desktop

How to start `translate` and bind keys on each desktop. The short version
is in the [README](../README.md#key-binds).

The daemon picks a backend from the session it starts in.

| Desktop | Backend | Captures | What works |
|---|---|---|---|
| Hyprland | `hyprland` | the game window | everything |
| Sway 1.12+ | `sway` | the game window | everything except `translate keys` |
| river, labwc, Wayfire, niri, other wlroots | `wayland` | the screen under the overlay | no `auto`, no pause on focus change |
| X11, any window manager | `x11` | the game window | everything except `translate keys` |
| GNOME, KDE Plasma, COSMIC on Wayland | `x11` through XWayland | the game window, if the game is an X11 client | same as X11, for X11 games |

`translate test-platform` prints the backend in use, the monitors and the
focused window's geometry. `TRANSLATE_BACKEND=hyprland|sway|wayland|x11`
overrides the choice. Set it for the daemon and for the commands you
bind.

## What has been tested

- Hyprland 0.56. I use it daily.
- X11, on a bare X server with gameplay video and simulated mouse input.
- XWayland mode and the generic `wayland` backend, run against Hyprland
  with the backend forced.
- The Sway backend is written against Sway's IPC docs and unit-tested on
  sample data. It hasn't been run on a real Sway yet.
- `select-text` has only been tested on X11.
- Nothing else on this page has been run.

Reports are welcome.

## Start it and bind keys

On every desktop, start `translate` once at login and bind keys to the
commands. The overlay doesn't take keyboard focus, so they have to be
global binds in the window manager or a hotkey daemon. Suggested keys:

| Key | Command | What it does |
|---|---|---|
| Super+T | `translate select` | pick the region to translate |
| Super+A | `translate auto` | find the dialogue box in the focused game |
| Super+Shift+T | `translate toggle` | show or hide the overlay |
| hold Super+Z | `translate peek on` on press, `translate peek off` on release | show the original text. Without release binds, bind `translate peek`, which toggles. |
| Super+C | `translate capture` | read the screen again |
| Super+Shift+C | `translate select-text` | turn mouse selection on or off |

## Hyprland

Everything works. Per-window capture needs Hyprland 0.5x with
`ext-image-copy-capture`. Older versions read the screen instead.
`hyprland.lua`:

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

Classic `hyprland.conf` uses `exec-once = translate`,
`bind = SUPER, T, exec, translate select` and
`bindr = SUPER, Z, exec, translate peek off`.
`translate keys` lists the binds it finds in your Hyprland config and
suggests free keys for the rest.

## Sway

Per-window capture needs Sway 1.12. Sway 1.11 and older read the screen,
like the generic backend below. `~/.config/sway/config`:

```
exec translate
bindsym $mod+t exec translate select
bindsym $mod+a exec translate auto
bindsym $mod+Shift+t exec translate toggle
bindsym --no-repeat $mod+z exec translate peek on
bindsym --release $mod+z exec translate peek off
```

## river, labwc, Wayfire, niri and other wlroots compositors

These have layer-shell and screencopy, but no window list the daemon can
read. It reads the screen under the overlay instead of the game window.
Its own boxes would show up in that shot, so it hides them while it takes
one. You'll see a short blink, and only when the screen has changed.

What's different from the other backends:

- Set `behavior.poll_interval_ms` (for example `1500`) to check the
  screen on a timer. With the default `0` it's only read when you run
  `translate select`, `capture` or `show`.
- `translate auto` and `behavior.follow_focus` need a window list and
  don't work.
- It can't see changes behind a fully opaque box. Keep some transparency
  in `render.background_color`. The default has some.
- The screen isn't read while `select-text` is on. The text won't follow
  the game until you turn it off.

Binds:

```sh
# river-classic / river 0.3: ~/.config/river/init
# river 0.4+ only uses the init file for autostart. Binds go in your
# window manager.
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

Windows, focus and monitors come from EWMH and RandR. Any window manager
works. The game window is captured by itself through Composite. The
overlay and any windows on top of it aren't in the OCR input.

- The overlay is an override-redirect window, cut with the SHAPE
  extension to what it draws. It works with or without a compositing
  manager. With one (picom, xfwm4's, KWin, Mutter) the boxes are
  see-through as configured. Without one they're opaque.
- Only the frame's border takes clicks. Drag the top edge to move it, and
  the other edges or the corners to resize. Boxes are click-through.
- `translate select` draws its own rubber band. Right click or any key
  cancels.
- The daemon serves the clipboard itself. Copied text goes away when the
  daemon quits.
- picom draws shadows around shaped windows. On picom v12 and newer,
  exclude the overlay with
  `rules = ({ match = "class_g = 'translate-overlay'"; shadow = false; fade = false; blur-background = false; });`.
  On older versions use
  `shadow-exclude = [ "class_g = 'translate-overlay'" ];`.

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
-- awesome: rc.lua (globalkeys). Start it with awful.spawn.once("translate").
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
# Xfce: Settings > Keyboard > Application Shortcuts, or:
xfconf-query -c xfce4-keyboard-shortcuts -p '/commands/custom/<Super>t' -n -t string -s 'translate select'
# start at login: Settings > Session and Startup > Application Autostart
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

Holding a key repeats it on X11. Some setups report that as release and
press pairs. `peek on` and `peek off` are safe to repeat.

## GNOME, KDE Plasma, COSMIC (Wayland sessions)

GNOME has no layer-shell. KDE and COSMIC have no screencopy. The native
Wayland backends need both, so here the daemon runs its X11 backend
through XWayland. It says so in the log.

- It can only read X11 game windows. Wine and Proton games are X11
  clients unless you turned the Wayland driver on. For native games,
  force X11 with `SDL_VIDEODRIVER=x11` or `QT_QPA_PLATFORM=xcb`. It can't
  see a native Wayland window.
- The overlay is an X11 window that stays above everything, fullscreen
  included. It's see-through, and click-through except for the frame
  border.
- `translate select` covers the screen with a see-through window for the
  drag. Right click cancels.
- Positions and sizes are in XWayland's own pixels. At 100% display scale
  that's the same as everywhere else. Fractional and 2x scaling haven't
  been tested. How X pixels map to the screen then depends on the
  desktop. On KDE, set legacy X11 apps to "Apply scaling themselves" to
  keep them 1:1.
- If the desktop has an X11 session, use that instead. It's better
  tested.

KDE: add one entry per command under System Settings > Keyboard >
Shortcuts > Add New > Command or Script. For autostart, use System
Settings > Autostart > Add and pick `translate`. KDE has no release
binds, so use `translate peek`.

GNOME:

```sh
P=/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/translate-select/
gsettings set org.gnome.settings-daemon.plugins.media-keys custom-keybindings "['$P']"
S=org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:$P
gsettings set $S name 'Translate select'
gsettings set $S command 'translate select'
gsettings set $S binding '<Super>t'
```

Use one path per command and list them all in `custom-keybindings`. For
autostart, put a `translate.desktop` in `~/.config/autostart` or use
GNOME Tweaks > Startup Applications.

## Tray

The tray icon is a StatusNotifierItem. It shows in waybar's `tray`
module, which is the usual choice on Hyprland, Sway, river, labwc,
Wayfire and niri. It also shows in swaybar, KDE Plasma, Xfce's panel
(Status Tray plugin), lxqt-panel and COSMIC's panel. GNOME needs the
"AppIndicator and KStatusNotifierItem Support" extension. i3bar and
polybar only do the old XEmbed protocol. Use `snixembed` as a bridge.

The tray is optional. Everything it does is also a command.
