// Text selection inside a drawn box: where a pointer position falls in the
// laid-out text, the rectangles that highlight a range, and the text of a
// range. It works on the renderer's own paragraph, laid out the way the
// `text` widget draws it, so positions match what is on screen.

use iced::widget::text::Wrapping;
use iced_graphics::text::Paragraph;
use iced_graphics::text::cosmic_text::Cursor;
use iced_runtime::core::text::{Alignment, Paragraph as _, Text};

/// A position in the text: (line, byte offset in that line). Lines are the
/// text's own, split at its line breaks; wrapping doesn't add any.
pub type Pos = (usize, usize);

/// `content` laid out like the rendered text (default font, line height and
/// shaping; word-or-glyph wrap) at `size` within `width`.
pub fn layout(content: &str, size: f32, width: f32, centered: bool) -> Paragraph {
    Paragraph::with_text(Text {
        content,
        bounds: iced::Size::new(width.max(1.0), f32::INFINITY),
        size: iced::Pixels(size),
        line_height: Default::default(),
        font: iced::Font::DEFAULT,
        align_x: if centered { Alignment::Center } else { Alignment::Default },
        align_y: iced::alignment::Vertical::Top,
        shaping: Default::default(),
        wrapping: Wrapping::WordOrGlyph,
    })
}

/// The position nearest to (x, y), relative to the text's top left. Points
/// outside the text land on the nearest row's start or end.
pub fn hit(p: &Paragraph, x: f32, y: f32) -> Option<Pos> {
    let bottom = (p.min_bounds().height - 0.5).max(0.0);
    let c = p.buffer().hit(x, y.clamp(0.0, bottom))?;
    Some((c.line, c.index))
}

/// Rectangles (x, y, width, height) covering the text between `a` and `b`,
/// one per wrapped row, relative to the text's top left.
pub fn rects(p: &Paragraph, a: Pos, b: Pos) -> Vec<(f32, f32, f32, f32)> {
    let (start, end) = ordered(a, b);
    if start == end {
        return Vec::new();
    }
    let (start, end) = (Cursor::new(start.0, start.1), Cursor::new(end.0, end.1));
    p.buffer()
        .layout_runs()
        .filter_map(|run| {
            let (x, w) = run.highlight(start, end)?;
            (w > 0.0).then_some((x, run.line_top, w, run.line_height))
        })
        .collect()
}

/// The text between `a` and `b`.
pub fn text(p: &Paragraph, a: Pos, b: Pos) -> String {
    let (start, end) = ordered(a, b);
    let lines = &p.buffer().lines;
    let mut out = String::new();
    for i in start.0..=end.0.min(lines.len().saturating_sub(1)) {
        let Some(line) = lines.get(i) else { break };
        let line = line.text();
        let from = if i == start.0 { boundary(line, start.1) } else { 0 };
        let to = if i == end.0 { boundary(line, end.1) } else { line.len() };
        if i > start.0 {
            out.push('\n');
        }
        out.push_str(&line[from.min(to)..to]);
    }
    out
}

/// The word around `at`: the run of letters and digits it is in (with
/// apostrophes and hyphens inside it), or the single character there.
/// Japanese has no spaces, so there it is the run up to the punctuation.
pub fn word(p: &Paragraph, at: Pos) -> (Pos, Pos) {
    let Some(line) = p.buffer().lines.get(at.0) else { return (at, at) };
    let line = line.text();
    let index = boundary(line, at.1);
    // The character under the pointer; at the end of the line, the last one.
    let Some((start, ch)) = line[index..]
        .char_indices()
        .next()
        .map(|(i, c)| (index + i, c))
        .or_else(|| line[..index].char_indices().next_back())
    else {
        return (at, at);
    };
    if !in_word(ch) {
        return ((at.0, start), (at.0, start + ch.len_utf8()));
    }
    let from = line[..start]
        .char_indices()
        .rev()
        .take_while(|&(_, c)| in_word(c))
        .last()
        .map_or(start, |(i, _)| i);
    let to = line[start..]
        .char_indices()
        .take_while(|&(_, c)| in_word(c))
        .last()
        .map_or(start, |(i, c)| start + i + c.len_utf8());
    ((at.0, from), (at.0, to))
}

/// The whole text.
pub fn all(p: &Paragraph) -> (Pos, Pos) {
    let lines = &p.buffer().lines;
    let last = lines.len().saturating_sub(1);
    ((0, 0), (last, lines.get(last).map_or(0, |l| l.text().len())))
}

fn in_word(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '\'' | '\u{2019}' | '-')
}

fn ordered(a: Pos, b: Pos) -> (Pos, Pos) {
    if a <= b { (a, b) } else { (b, a) }
}

/// `index` moved back to a character boundary of `s` (and into it).
fn boundary(s: &str, index: usize) -> usize {
    let mut i = index.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    /// None when no font is installed (nothing gets laid out).
    fn para(content: &str, width: f32) -> Option<Paragraph> {
        let p = layout(content, 20.0, width, false);
        (p.min_bounds().width > 1.0).then_some(p)
    }

    #[test]
    fn a_point_maps_to_the_nearest_position_in_its_row() {
        let Some(p) = para("hello world", 1000.0) else { return };
        assert_eq!(hit(&p, -5.0, 5.0), Some((0, 0)));
        assert_eq!(hit(&p, 900.0, 5.0), Some((0, 11)));
        // Above and below the text: still the only row.
        assert_eq!(hit(&p, 900.0, -50.0), Some((0, 11)));
        assert_eq!(hit(&p, -5.0, 500.0), Some((0, 0)));
        let (x, _, w, _) = rects(&p, (0, 0), (0, 5))[0];
        let middle = hit(&p, x + w + 1.0, 5.0).unwrap();
        assert!(middle == (0, 5) || middle == (0, 6), "{middle:?}");
    }

    #[test]
    fn a_range_is_highlighted_row_by_row() {
        let Some(p) = para("hello world", 1000.0) else { return };
        assert!(rects(&p, (0, 3), (0, 3)).is_empty());
        let one = rects(&p, (0, 0), (0, 5));
        assert_eq!(one.len(), 1);
        let whole = rects(&p, (0, 11), (0, 0)); // backwards is the same range
        assert_eq!(whole.len(), 1);
        assert!(whole[0].2 > one[0].2);

        // Narrow enough to wrap after "hello": two rows, the second lower.
        let wrap_at = whole[0].2 * 0.7;
        let Some(p) = para("hello world", wrap_at) else { return };
        let rows = rects(&p, (0, 0), (0, 11));
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert!(rows[1].1 > rows[0].1);
    }

    #[test]
    fn the_text_of_a_range_spans_lines() {
        let Some(p) = para("one two\nthree", 1000.0) else { return };
        assert_eq!(text(&p, (0, 4), (0, 7)), "two");
        assert_eq!(text(&p, (1, 3), (0, 4)), "two\nthr");
        let (a, b) = all(&p);
        assert_eq!(text(&p, a, b), "one two\nthree");
        // Offsets past the end or inside a character don't panic.
        let Some(p) = para("日本語", 1000.0) else { return };
        assert_eq!(text(&p, (0, 1), (0, 99)), "日本語");
    }

    #[test]
    fn a_word_is_the_run_of_letters_around_the_position() {
        let Some(p) = para("don't go, well-known!", 1000.0) else { return };
        let pick = |at| {
            let (a, b) = word(&p, (0, at));
            text(&p, a, b)
        };
        assert_eq!(pick(0), "don't");
        assert_eq!(pick(4), "don't");
        assert_eq!(pick(6), "go");
        assert_eq!(pick(8), ",");
        assert_eq!(pick(12), "well-known");
        assert_eq!(pick(21), "!"); // end of the line: the last character
        let Some(p) = para("いきなり暴力は、やめてよ", 1000.0) else { return };
        let (a, b) = word(&p, (0, 3));
        assert_eq!(text(&p, a, b), "いきなり暴力は");
    }
}
