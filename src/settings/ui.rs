// Shared building blocks and styles for the settings pages, so spacing,
// type sizes and colors stay consistent. Colors come from the theme's
// palette (the window follows the system light/dark preference).

use super::Message;
use iced::widget::{Space, button, column, container, row, text, tooltip};
use iced::{Alignment, Background, Border, Color, Element, Font, Length, Theme, font};

pub const PAGE_SPACING: f32 = 18.0;
pub const CARD_SPACING: f32 = 14.0;
pub const LABEL_SIZE: f32 = 14.0;
pub const HELP_SIZE: f32 = 12.0;
pub const TITLE_SIZE: f32 = 22.0;
pub const CARD_TITLE_SIZE: f32 = 16.0;
/// Width of short inputs (numbers, colors).
pub const SHORT_INPUT: f32 = 130.0;
pub const INPUT_PADDING: u16 = 6;

pub const BOLD: Font = Font { weight: font::Weight::Bold, ..Font::DEFAULT };

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Info,
    Good,
    Warn,
    Bad,
}

pub fn muted(theme: &Theme) -> text::Style {
    text::Style { color: Some(theme.extended_palette().background.base.text.scale_alpha(0.62)) }
}

pub fn tone_text(tone: Tone) -> impl Fn(&Theme) -> text::Style {
    move |theme: &Theme| {
        let p = theme.extended_palette();
        let color = match tone {
            Tone::Info => p.primary.base.color,
            Tone::Good => p.success.base.color,
            // The stock warning yellow is unreadable on light themes.
            Tone::Warn if !p.is_dark => Color::from_rgb(0.62, 0.42, 0.0),
            Tone::Warn => p.warning.base.color,
            Tone::Bad => p.danger.base.color,
        };
        // The stock accents are dim as text on dark backgrounds.
        let color = if p.is_dark { mix(color, Color::WHITE, 0.3) } else { color };
        text::Style { color: Some(color) }
    }
}

fn mix(a: Color, b: Color, t: f32) -> Color {
    Color { r: a.r + (b.r - a.r) * t, g: a.g + (b.g - a.g) * t, b: a.b + (b.b - a.b) * t, a: a.a }
}

/// Small muted explanation text.
pub fn help<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(HELP_SIZE).style(muted)
}

pub fn label<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(LABEL_SIZE)
}

pub fn strong<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(LABEL_SIZE).font(BOLD)
}

pub fn tone<'a>(s: impl text::IntoFragment<'a>, t: Tone) -> iced::widget::Text<'a> {
    text(s).size(HELP_SIZE + 1.0).style(tone_text(t))
}

/// A titled group of settings.
pub fn card<'a>(
    title: &'a str,
    blurb: Option<&'a str>,
    body: Vec<Element<'a, Message>>,
) -> Element<'a, Message> {
    let mut head = column![text(title).size(CARD_TITLE_SIZE).font(BOLD)].spacing(2);
    if let Some(b) = blurb {
        head = head.push(help(b));
    }
    let content = column![head].push(column(body).spacing(CARD_SPACING)).spacing(12);
    container(content)
        .padding(16)
        .width(Length::Fill)
        .style(card_style)
        .into()
}

fn card_style(theme: &Theme) -> container::Style {
    let p = theme.extended_palette();
    container::Style {
        background: Some(Background::Color(p.background.weakest.color)),
        border: Border { color: p.background.weak.color, width: 1.0, radius: 8.0.into() },
        ..container::Style::default()
    }
}

/// A colored notice strip.
pub fn banner<'a>(t: Tone, body: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    container(body)
        .padding([10, 14])
        .width(Length::Fill)
        .style(move |theme: &Theme| {
            let p = theme.extended_palette();
            let c = match t {
                Tone::Info => p.primary.base.color,
                Tone::Good => p.success.base.color,
                Tone::Warn => p.warning.base.color,
                Tone::Bad => p.danger.base.color,
            };
            container::Style {
                background: Some(Background::Color(c.scale_alpha(0.12))),
                border: Border { color: c.scale_alpha(0.55), width: 1.0, radius: 6.0.into() },
                ..container::Style::default()
            }
        })
        .into()
}

/// One setting: label (+ help) on the left, control (+ problem) on the
/// right. Errors block saving; warnings are advice.
pub fn field<'a>(
    name: &'a str,
    explain: Option<&'a str>,
    control: impl Into<Element<'a, Message>>,
    error: Option<&'a String>,
    warning: Option<&'a String>,
) -> Element<'a, Message> {
    let mut left = column![label(name)].spacing(3);
    if let Some(h) = explain {
        left = left.push(help(h));
    }
    let mut right = column![control.into()].spacing(4);
    if let Some(e) = error {
        right = right.push(tone(format!("✕ {e}"), Tone::Bad));
    } else if let Some(w) = warning {
        right = right.push(tone(format!("⚠ {w}"), Tone::Warn));
    }
    row![left.width(Length::FillPortion(5)), right.width(Length::FillPortion(7))]
        .spacing(16)
        .align_y(Alignment::Start)
        .into()
}

/// A whole-width toggle setting with an explanation underneath. No `msg`
/// = greyed out.
pub fn switch<'a>(
    on: bool,
    name: &'a str,
    explain: Option<&'a str>,
    msg: Option<impl Fn(bool) -> Message + 'a>,
) -> Element<'a, Message> {
    let t = iced::widget::toggler(on).label(name).text_size(LABEL_SIZE).on_toggle_maybe(msg).spacing(10);
    match explain {
        Some(h) => column![t, container(help(h)).padding(iced::Padding { left: 46.0, ..Default::default() })]
            .spacing(2)
            .into(),
        None => t.into(),
    }
}

/// Mutually exclusive choices as a row of buttons. `enabled` = false greys
/// them all out (the selected one still shows).
pub fn segmented<'a>(
    options: Vec<(&'a str, Message, bool)>,
    enabled: bool,
) -> Element<'a, Message> {
    let mut r = row![].spacing(0);
    let n = options.len();
    for (i, (name, msg, selected)) in options.into_iter().enumerate() {
        let radius = match (i, n) {
            (_, 1) => iced::border::Radius::new(6.0),
            (0, _) => iced::border::Radius::new(0.0).left(6.0),
            (i, n) if i == n - 1 => iced::border::Radius::new(0.0).right(6.0),
            _ => iced::border::Radius::new(0.0),
        };
        let b = button(text(name).size(LABEL_SIZE))
            .padding([7, 18])
            .on_press_maybe((enabled && !selected).then_some(msg))
            .style(move |theme: &Theme, status| segment_style(theme, status, selected, enabled, radius));
        r = r.push(b);
    }
    r.into()
}

fn segment_style(
    theme: &Theme,
    status: button::Status,
    selected: bool,
    enabled: bool,
    radius: iced::border::Radius,
) -> button::Style {
    let p = theme.extended_palette();
    let (bg, fg) = if selected {
        let c = if enabled { p.primary.base } else { p.background.strong };
        (c.color, c.text)
    } else {
        match status {
            button::Status::Hovered => (p.background.weak.color, p.background.weak.text),
            button::Status::Pressed => (p.background.strong.color, p.background.strong.text),
            button::Status::Disabled => {
                (p.background.base.color, p.background.base.text.scale_alpha(0.45))
            }
            button::Status::Active => (p.background.base.color, p.background.base.text),
        }
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: fg,
        border: Border { color: p.background.strong.color, width: 1.0, radius },
        ..button::Style::default()
    }
}

/// Sidebar entry. `marker`: Some(Tone::Bad) = has errors, Some(Tone::Info)
/// = unsaved changes.
pub fn nav_item<'a>(
    name: &'a str,
    selected: bool,
    marker: Option<Tone>,
    indent: bool,
    msg: Message,
) -> Element<'a, Message> {
    let mut r = row![text(name).size(LABEL_SIZE)].spacing(6).align_y(Alignment::Center);
    r = r.push(Space::new().width(Length::Fill));
    match marker {
        Some(Tone::Bad) => r = r.push(tone("!", Tone::Bad).font(BOLD)),
        Some(t) => r = r.push(tone("●", t).size(10.0)),
        None => {}
    }
    let pad_left = if indent { 26.0 } else { 12.0 };
    button(r)
        .width(Length::Fill)
        .padding(iced::Padding { top: 7.0, bottom: 7.0, left: pad_left, right: 10.0 })
        .on_press(msg)
        .style(move |theme: &Theme, status| {
            let p = theme.extended_palette();
            let bg = if selected {
                Some(p.primary.weak.color.scale_alpha(0.55))
            } else if matches!(status, button::Status::Hovered) {
                Some(p.background.weak.color)
            } else {
                None
            };
            button::Style {
                background: bg.map(Background::Color),
                text_color: p.background.base.text,
                border: Border { radius: 6.0.into(), ..Border::default() },
                ..button::Style::default()
            }
        })
        .into()
}

/// A small filled square showing a color (with a border so white and
/// transparent colors stay visible).
pub fn swatch<'a>(c: Option<Color>) -> Element<'a, Message> {
    container(Space::new().width(22).height(22))
        .style(move |theme: &Theme| {
            let p = theme.extended_palette();
            container::Style {
                background: c.map(Background::Color),
                border: Border { color: p.background.strong.color, width: 1.0, radius: 4.0.into() },
                ..container::Style::default()
            }
        })
        .into()
}

/// Wrap `content` with a hover explanation.
pub fn tip<'a>(content: impl Into<Element<'a, Message>>, explain: &'a str) -> Element<'a, Message> {
    tooltip(
        content,
        container(text(explain).size(HELP_SIZE)).padding(8).max_width(320).style(container::rounded_box),
        tooltip::Position::Top,
    )
    .into()
}

/// A key/value line for read-only status.
pub fn kv<'a>(k: &'a str, v: String) -> Element<'a, Message> {
    row![text(k).size(LABEL_SIZE).style(muted).width(Length::Fixed(150.0)), text(v).size(LABEL_SIZE)]
        .spacing(12)
        .into()
}

/// Link-style button that jumps somewhere.
pub fn link<'a>(name: &'a str, msg: Message) -> Element<'a, Message> {
    button(text(name).size(HELP_SIZE + 1.0))
        .padding(0)
        .on_press(msg)
        .style(|theme: &Theme, status| {
            let p = theme.extended_palette();
            let c = if matches!(status, button::Status::Hovered) {
                p.primary.strong.color
            } else {
                p.primary.base.color
            };
            button::Style { text_color: c, ..button::Style::default() }
        })
        .into()
}

pub fn humanize(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
