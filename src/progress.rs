//! Live progress on stderr while reading: a bar with elapsed/estimated time,
//! and below it a few lines of the *raw* source (Markdown, code blocks and
//! all), the line being read in the middle, brightening from dim as it's spoken.
//!
//! Progress follows *playback*, not synthesis (which runs ahead): the worker
//! records each chunk in a [`Track`] with its sample count and the span of
//! source it was spoken from, and playback counts samples actually played,
//! so the two map onto each other.
use console::{Term, measure_text_width, style};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle, TermLike};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::io::{self, IsTerminal};
use std::ops::Range;
use std::sync::atomic::{self, AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::kokoro::SAMPLE_RATE;

/// Redraw rate cap. Redraws only happen when something visible changes
/// (~15/s while speaking), so this just has to be high enough never to drop one.
const REDRAW_HZ: u8 = 250;

/// If the played-samples counter hasn't moved for this long, playback has
/// stalled (e.g. waiting for the first chunk) and the clock stops too.
const STALL: Duration = Duration::from_millis(150);

/// Time constant (seconds) for pulling the clock towards the real counter:
/// long enough to smooth out its block-sized jumps, short enough to track drift.
const CLOCK_TAU: f64 = 0.3;

/// The furthest the clock may run ahead of the counter: ~50 ms of audio.
const CLOCK_LEAD: f64 = 1200.0;

/// Display columns a tab expands to in the preview.
const TAB_WIDTH: usize = 4;

/// One synthesised chunk: where it ends in samples and spoken characters, and
/// the span of source (byte offsets, fractional) it was spoken from.
#[derive(Debug, Clone, Copy)]
struct Mark {
    samples_end: u64,
    chars_end: usize,
    source_start: f64,
    source_end: f64,
}

/// Timing of everything synthesised so far, shared between the synthesis
/// worker (which appends) and the display (which reads).
pub struct Track {
    /// Per paragraph: spoken length in chars, and its source byte range.
    paragraphs: Vec<(usize, Range<usize>)>,
    inner: Mutex<TrackInner>,
    /// Samples played so far, incremented by `audio::Counted` on the audio thread.
    played: Arc<AtomicU64>,
}

#[derive(Default)]
struct TrackInner {
    marks: Vec<Mark>,
    /// Spoken chars already covered by chunks of the paragraph being synthesised.
    consumed: usize,
}

impl Track {
    /// A track for paragraphs of `(spoken text, source byte range)`.
    pub fn new<'a>(paragraphs: impl IntoIterator<Item = (&'a str, Range<usize>)>) -> Self {
        Self {
            paragraphs: paragraphs
                .into_iter()
                .map(|(text, source)| (text.chars().count(), source))
                .collect(),
            inner: Mutex::default(),
            played: Arc::default(),
        }
    }

    /// Spoken characters in all paragraphs, the bar's length.
    pub fn total_chars(&self) -> usize {
        self.paragraphs.iter().map(|(chars, _)| chars + 1).sum()
    }

    /// Records a synthesised chunk of `paragraph`; call before its audio is
    /// queued, so the display never sees samples it can't place. Its source
    /// span is its share of the paragraph's, assuming text maps evenly.
    pub fn add_chunk(&self, paragraph: usize, text: &str, pause_after: bool, samples: usize) {
        let (para_chars, source) = self.paragraphs[paragraph].clone();
        let mut inner = self.inner.lock().expect("track lock poisoned");
        let chars = text.chars().count() + 1;
        // +1 for the separator, as each chunk counts one too
        let fraction = |consumed: usize| (consumed as f64 / (para_chars + 1) as f64).min(1.0);
        let start = fraction(inner.consumed);
        // the paragraph's last chunk runs to its end, whatever the char count says
        let end = if pause_after {
            1.0
        } else {
            fraction(inner.consumed + chars)
        };
        inner.consumed = if pause_after {
            0
        } else {
            inner.consumed + chars
        };
        let span = (source.end - source.start) as f64;
        let prev = inner.marks.last().copied();
        inner.marks.push(Mark {
            samples_end: prev.map_or(0, |m| m.samples_end) + samples as u64,
            chars_end: prev.map_or(0, |m| m.chars_end) + chars,
            source_start: source.start as f64 + start * span,
            source_end: source.start as f64 + end * span,
        });
    }

    /// The counter playback increments per sample played.
    pub fn played_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.played)
    }

    /// Spoken characters synthesised so far (for the WAV-writing bar).
    fn synthesized_chars(&self) -> usize {
        let inner = self.inner.lock().expect("track lock poisoned");
        inner.marks.last().map_or(0, |m| m.chars_end)
    }

    /// `(spoken chars, source byte offset)` after `played` samples.
    fn position(&self, played: u64) -> (f64, f64) {
        position(
            &self.inner.lock().expect("track lock poisoned").marks,
            played,
        )
    }
}

/// Interpolates `(spoken chars, source byte offset)` at `played` samples,
/// assuming speech is spread evenly over each chunk. The source position
/// jumps between chunks, skipping whatever wasn't spoken (e.g. code blocks).
fn position(marks: &[Mark], played: u64) -> (f64, f64) {
    let (mut samples_start, mut chars_start) = (0, 0);
    for mark in marks {
        if played < mark.samples_end {
            let f = (played - samples_start) as f64 / (mark.samples_end - samples_start) as f64;
            let chars = chars_start as f64 + f * (mark.chars_end - chars_start) as f64;
            let source = mark.source_start + f * (mark.source_end - mark.source_start);
            return (chars, source);
        }
        (samples_start, chars_start) = (mark.samples_end, mark.chars_end);
    }
    marks
        .last()
        .map_or((0.0, 0.0), |m| (m.chars_end as f64, m.source_end))
}

/// Starts/ends a DEC "synchronized output" update (mode 2026): the terminal
/// holds off painting between the two, so it never shows a half-redrawn frame.
/// Terminals without support ignore both.
const BEGIN_SYNC: &str = "\x1b[?2026h";
const END_SYNC: &str = "\x1b[?2026l";

/// stderr wrapped so each indicatif redraw is one synchronized update.
/// indicatif erases every line before rewriting them, which flickers when the
/// terminal paints mid-redraw. Every draw ends with `flush`, so the first
/// write after a flush opens the update and the flush closes it; the buffered
/// `Term` sends the whole frame in a single write.
#[derive(Debug)]
struct SyncTerm {
    term: Term,
    in_frame: AtomicBool,
}

impl SyncTerm {
    fn new() -> Self {
        Self {
            term: Term::buffered_stderr(),
            in_frame: AtomicBool::new(false),
        }
    }

    /// Opens the synchronized update if this is the frame's first output.
    fn begin(&self) -> io::Result<()> {
        if self.in_frame.swap(true, atomic::Ordering::Relaxed) {
            Ok(())
        } else {
            self.term.write_str(BEGIN_SYNC)
        }
    }
}

impl TermLike for SyncTerm {
    fn width(&self) -> u16 {
        self.term.size().1
    }

    fn height(&self) -> u16 {
        self.term.size().0
    }

    fn move_cursor_up(&self, n: usize) -> io::Result<()> {
        self.begin()?;
        self.term.move_cursor_up(n)
    }

    fn move_cursor_down(&self, n: usize) -> io::Result<()> {
        self.begin()?;
        self.term.move_cursor_down(n)
    }

    fn move_cursor_right(&self, n: usize) -> io::Result<()> {
        self.begin()?;
        self.term.move_cursor_right(n)
    }

    fn move_cursor_left(&self, n: usize) -> io::Result<()> {
        self.begin()?;
        self.term.move_cursor_left(n)
    }

    fn write_line(&self, s: &str) -> io::Result<()> {
        self.begin()?;
        self.term.write_line(s)
    }

    fn write_str(&self, s: &str) -> io::Result<()> {
        self.begin()?;
        self.term.write_str(s)
    }

    fn clear_line(&self) -> io::Result<()> {
        self.begin()?;
        self.term.clear_line()
    }

    fn flush(&self) -> io::Result<()> {
        if self.in_frame.swap(false, atomic::Ordering::Relaxed) {
            self.term.write_str(END_SYNC)?;
        }
        self.term.flush()
    }
}

/// Columns a char takes in the preview: tabs expand, control chars vanish.
fn char_width(c: char) -> usize {
    match c {
        '\t' => TAB_WIDTH,
        c if c.is_control() => 0,
        c => measure_text_width(c.encode_utf8(&mut [0; 4])),
    }
}

/// Splits `source` into display lines of at most `width` columns, as byte
/// ranges: at newlines, then at the last space that fits, else mid-word.
/// Ranges exclude the newline (and a CRLF's `\r`); blank lines are empty.
fn wrap(source: &str, width: usize) -> Vec<Range<usize>> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut offset = 0;
    for raw in source.split('\n') {
        let line_end = offset + raw.trim_end_matches('\r').len();
        let mut start = offset;
        let mut cols = 0;
        // byte offset just after the last space in the current segment
        let mut after_space = None;
        for (i, c) in source[offset..line_end].char_indices() {
            let at = offset + i;
            let w = char_width(c);
            if cols + w > width && at > start {
                let end = after_space.unwrap_or(at);
                lines.push(start..end);
                start = end;
                cols = source[start..at].chars().map(char_width).sum();
                after_space = None;
            }
            cols += w;
            if c == ' ' {
                after_space = Some(at + 1);
            }
        }
        lines.push(start..line_end);
        offset += raw.len() + 1;
    }
    lines
}

/// `text` as shown in the preview: tabs expanded, control chars dropped.
fn printable(text: &str) -> String {
    text.chars()
        .filter_map(|c| match c {
            '\t' => Some(" ".repeat(TAB_WIDTH)),
            c if c.is_control() => None,
            c => Some(c.to_string()),
        })
        .collect()
}

/// The `count` display lines of `source` around `cursor` (a byte offset),
/// the cursor's line in the middle: lines before it normal, lines after
/// dimmed, and the cursor's line split between the two. Padded with blank
/// lines at either end so the height never changes.
fn preview(source: &str, lines: &[Range<usize>], cursor: usize, count: usize) -> String {
    let mut cursor = cursor.min(source.len());
    while !source.is_char_boundary(cursor) {
        cursor -= 1;
    }
    let current = lines
        .partition_point(|l| l.start <= cursor)
        .saturating_sub(1);
    // lines shown above the cursor's line
    let above = count.saturating_sub(1) / 2;
    let dim = |text: &str| style(printable(text)).for_stderr().dim().to_string();
    (0..count)
        .map(|row| {
            // None (blank padding) above the first line or past the last
            let index = (current + row).checked_sub(above);
            let Some(line) = index.and_then(|i| lines.get(i)) else {
                return String::new();
            };
            let text = &source[line.clone()];
            match row.cmp(&above) {
                Ordering::Less => printable(text),
                Ordering::Greater => dim(text),
                Ordering::Equal => {
                    let split = cursor.clamp(line.start, line.end) - line.start;
                    let (spoken, upcoming) = text.split_at(split);
                    format!("{}{}", printable(spoken), dim(upcoming))
                }
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A smooth playback position in samples. The played-samples counter jumps
/// in blocks as the audio device pulls buffers, which makes the highlight
/// stutter; this advances with the wall clock instead, nudged towards the
/// counter, never backwards, and stopping when playback stalls.
struct Clock {
    samples: f64,
    last_update: Instant,
    counter: u64,
    counter_changed: Instant,
}

impl Clock {
    fn new(now: Instant) -> Self {
        Self {
            samples: 0.0,
            last_update: now,
            counter: 0,
            counter_changed: now,
        }
    }

    /// Advances to `now` given the latest `counter` value; returns the position.
    fn advance(&mut self, counter: u64, now: Instant) -> f64 {
        if counter != self.counter {
            self.counter = counter;
            self.counter_changed = now;
        }
        let dt = now.duration_since(self.last_update).as_secs_f64();
        let mut samples = self.samples;
        if now.duration_since(self.counter_changed) < STALL {
            samples += dt * f64::from(SAMPLE_RATE);
        }
        // time-based, so the smoothing doesn't depend on how often we're called
        samples += (counter as f64 - samples) * (1.0 - (-dt / CLOCK_TAU).exp());
        self.samples = samples.min(counter as f64 + CLOCK_LEAD).max(self.samples);
        self.last_update = now;
        self.samples
    }
}

/// `m:ss`, for the elapsed/estimated times.
fn minutes(secs: f64) -> String {
    let secs = secs.max(0.0) as u64;
    format!("{}:{:02}", secs / 60, secs % 60)
}

/// What the bar tracks.
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// Speech being played: bar, times and the source preview.
    Playback,
    /// A WAV being written: bar of text synthesised so far.
    Synthesis,
}

/// The source wrapped to the terminal width (re-wrapped when it changes),
/// minus blank lines.
#[derive(Default)]
struct Wrapped {
    width: usize,
    lines: Vec<Range<usize>>,
}

/// The on-screen display. Hidden (every method a no-op) unless enabled and
/// stderr is a terminal, so pipes and scripts see no escape codes.
pub struct Display {
    bar: ProgressBar,
    track: Arc<Track>,
    mode: Mode,
    /// The raw input the paragraphs' source ranges index into.
    source: String,
    preview_lines: usize,
    clock: RefCell<Clock>,
    /// What's on screen (preview, bar position, prefix), to skip no-op redraws.
    shown: RefCell<(String, u64, String)>,
    wrapped: RefCell<Wrapped>,
}

impl Display {
    /// Creates the display; `source` is the raw input `track`'s paragraph
    /// ranges index into, `preview_lines` how many of its lines to show.
    pub fn new(
        track: Arc<Track>,
        source: String,
        mode: Mode,
        enabled: bool,
        preview_lines: usize,
    ) -> Self {
        let bar = if enabled && io::stderr().is_terminal() {
            let template = if mode == Mode::Playback && preview_lines > 0 {
                "{wide_bar} {percent:>3}%  {prefix}\n{msg}"
            } else {
                "{wide_bar} {percent:>3}%  {prefix}"
            };
            let bar = ProgressBar::with_draw_target(
                Some(track.total_chars() as u64),
                ProgressDrawTarget::term_like_with_hz(Box::new(SyncTerm::new()), REDRAW_HZ),
            );
            bar.set_style(
                ProgressStyle::with_template(template)
                    .expect("valid template")
                    .progress_chars("█▉▊▋▌▍▎▏ "),
            );
            bar
        } else {
            ProgressBar::hidden()
        };
        Self {
            bar,
            track,
            mode,
            source,
            preview_lines,
            clock: RefCell::new(Clock::new(Instant::now())),
            shown: RefCell::default(),
            wrapped: RefCell::default(),
        }
    }

    /// A handle for clearing the display from the Ctrl-C handler.
    pub fn bar(&self) -> ProgressBar {
        self.bar.clone()
    }

    /// Redraws from the current playback (or synthesis) position if anything
    /// visible changed. Cheap otherwise, so call every few milliseconds: each
    /// highlight step then lands within a few ms of when it's due.
    pub fn update(&self) {
        if self.bar.is_hidden() {
            return;
        }
        if self.mode == Mode::Synthesis {
            self.bar.set_position(self.track.synthesized_chars() as u64);
            self.bar.set_prefix("synthesising");
            return;
        }
        let counter = self.track.played.load(atomic::Ordering::Relaxed);
        let played = self.clock.borrow_mut().advance(counter, Instant::now()) as u64;
        let (chars, source_pos) = self.track.position(played);
        let elapsed = played as f64 / f64::from(SAMPLE_RATE);
        let total = self.bar.length().unwrap_or(1).max(1) as f64;
        // estimate the total from the speaking rate so far, once it's settled
        let estimate = if chars > 50.0 && elapsed > 2.0 {
            format!(" / ~{}", minutes(elapsed * total / chars))
        } else {
            String::new()
        };
        let message = if self.preview_lines > 0 {
            let width = Term::stderr().size().1 as usize;
            let mut wrapped = self.wrapped.borrow_mut();
            if wrapped.width != width || wrapped.lines.is_empty() {
                // blank lines dropped, so the preview shows only text
                let mut lines = wrap(&self.source, width);
                lines.retain(|line| !self.source[line.clone()].trim().is_empty());
                *wrapped = Wrapped { width, lines };
            }
            preview(
                &self.source,
                &wrapped.lines,
                source_pos as usize,
                self.preview_lines,
            )
        } else {
            String::new()
        };
        let bar_position = (chars as u64).min(total as u64);
        let prefix = format!("{}{estimate}", minutes(elapsed));
        let mut shown = self.shown.borrow_mut();
        if shown.1 != bar_position {
            self.bar.set_position(bar_position);
        }
        if shown.2 != prefix {
            self.bar.set_prefix(prefix.clone());
        }
        if shown.0 != message {
            self.bar.set_message(message.clone());
        }
        *shown = (message, bar_position, prefix);
    }

    /// Removes the display from the terminal.
    pub fn finish(&self) {
        self.bar.finish_and_clear();
    }
}

#[cfg(test)]
mod tests {
    use super::{CLOCK_LEAD, Clock, STALL, Track, minutes, preview, wrap};
    use std::time::{Duration, Instant};

    /// The clock moves at real time between counter jumps, never backwards,
    /// stays near the counter, and stops when the counter stalls.
    #[test]
    fn clock() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut clock = Clock::new(t0);
        // counter jumps by 10 ms blocks (240 samples) every 10 ms
        let mut last = 0.0;
        for ms in (10..=500).step_by(5) {
            let pos = clock.advance(ms / 10 * 240, at(ms));
            assert!(pos >= last, "went backwards at {ms} ms");
            assert!(
                (pos - (ms * 24) as f64).abs() < CLOCK_LEAD + 240.0,
                "{pos} at {ms} ms"
            );
            last = pos;
        }
        // the counter stops: the clock settles on it rather than running on
        for k in 2..20 {
            assert!(clock.advance(12_000, at(500) + STALL * k) <= 12_000.0 + 1.0);
        }
        assert_eq!(minutes(125.9), "2:05");
    }

    /// Chunks map onto their share of the paragraph's source; the source
    /// position jumps over gaps between paragraphs (e.g. a code block).
    #[test]
    fn source_mapping() {
        // paragraph 0 is source 0..10, paragraph 1 is 50..60 (a code block between)
        let track = Track::new([("aaaa bbbb", 0..10), ("cccc", 50..60)]);
        track.add_chunk(0, "aaaa", false, 100);
        track.add_chunk(0, "bbbb", true, 100);
        track.add_chunk(1, "cccc", true, 100);
        let source = |played| track.position(played).1;
        assert!((source(0) - 0.0).abs() < 1e-9);
        // "aaaa " is half the paragraph's 10 chars (incl. separator)
        assert!((source(50) - 2.5).abs() < 1e-9);
        assert!((source(100) - 5.0).abs() < 1e-9);
        assert!((source(199) - 10.0).abs() < 0.1);
        assert!((source(200) - 50.0).abs() < 1e-9);
        assert!((source(1_000) - 60.0).abs() < 1e-9);
        assert_eq!(track.position(1_000).0, 15.0);
        assert_eq!(track.total_chars(), 15);
    }

    /// Lines break at newlines, then at spaces, then mid-word; blank lines
    /// and CRLF endings are handled.
    #[test]
    fn wrapping() {
        let source = "the quick brown fox\r\n\njumps supercalifragilistic\n";
        let lines: Vec<&str> = wrap(source, 10).into_iter().map(|r| &source[r]).collect();
        assert_eq!(
            lines,
            [
                "the quick ",
                "brown fox",
                "",
                "jumps ",
                "supercalif",
                "ragilistic",
                ""
            ]
        );
    }

    /// The cursor's line sits in the middle, split normal/dim; earlier lines
    /// are normal, later ones dim, with blank padding at the top.
    #[test]
    fn previewing() {
        console::set_colors_enabled_stderr(true);
        let source = "# Title\n\nfirst line\nsecond line\n```\ncode\n```";
        let lines = wrap(source, 40);
        let at = source.find("second").unwrap() + 3;
        let shown = preview(source, &lines, at, 5);
        let plain: Vec<String> = shown
            .lines()
            .map(|l| console::strip_ansi_codes(l).into_owned())
            .collect();
        assert_eq!(plain, ["", "first line", "second line", "```", "code"]);
        let rows: Vec<&str> = shown.lines().collect();
        assert_eq!(rows[1], "first line", "earlier lines aren't styled");
        assert!(rows[2].starts_with("sec\u{1b}["), "{:?}", rows[2]);
        assert_ne!(rows[4], "code", "later lines are dimmed");
        // at the very top, the first line is in the middle
        let top = preview(source, &lines, 0, 5);
        assert!(top.starts_with("\n\n"), "{top:?}");
    }
}
