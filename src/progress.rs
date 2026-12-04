//! Live progress on stderr while reading: a bar with elapsed/estimated time,
//! and below it the line of text being spoken (word-wrapped to the terminal),
//! filling from dim to normal as it's read, then moving on to the next line.
//!
//! Progress follows *playback*, not synthesis (which runs ahead): the worker
//! records each chunk's text and sample count in a [`Track`], and playback
//! counts samples actually played, so the two map onto each other.
use console::{Term, style};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::cell::RefCell;
use std::io::{self, IsTerminal};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::kokoro::SAMPLE_RATE;

/// Marks a paragraph end in the track text: always starts a new display line.
const PARAGRAPH_BREAK: char = '\n';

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

/// The end of one synthesised chunk: cumulative samples and text characters.
#[derive(Debug, Clone, Copy)]
struct Mark {
    samples_end: u64,
    chars_end: usize,
}

/// Text and timing of everything synthesised so far, shared between the
/// synthesis worker (which appends) and the display (which reads).
#[derive(Default)]
pub struct Track {
    inner: Mutex<TrackInner>,
    /// Samples played so far, incremented by `audio::Counted` on the audio thread.
    played: Arc<AtomicU64>,
}

#[derive(Default)]
struct TrackInner {
    /// The display text: chunk texts joined by spaces or paragraph breaks.
    text: Vec<char>,
    marks: Vec<Mark>,
}

impl Track {
    /// Records a synthesised chunk; call before its audio is queued, so the
    /// display never sees samples it can't place.
    pub fn add_chunk(&self, text: &str, pause_after: bool, samples: usize) {
        let mut inner = self.inner.lock().expect("track lock poisoned");
        inner.text.extend(text.chars());
        inner
            .text
            .push(if pause_after { PARAGRAPH_BREAK } else { ' ' });
        let samples_end = inner.marks.last().map_or(0, |m| m.samples_end) + samples as u64;
        let chars_end = inner.text.len();
        inner.marks.push(Mark {
            samples_end,
            chars_end,
        });
    }

    /// The counter playback increments per sample played.
    pub fn played_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.played)
    }

    /// Characters synthesised so far (for the WAV-writing bar).
    fn synthesized_chars(&self) -> usize {
        self.inner.lock().expect("track lock poisoned").text.len()
    }
}

/// Interpolates the character position of `played` samples within `marks`,
/// assuming speech is spread evenly over each chunk's characters.
fn char_position(marks: &[Mark], played: u64) -> f64 {
    let mut prev = Mark {
        samples_end: 0,
        chars_end: 0,
    };
    for &mark in marks {
        if played < mark.samples_end {
            let fraction =
                (played - prev.samples_end) as f64 / (mark.samples_end - prev.samples_end) as f64;
            return prev.chars_end as f64 + fraction * (mark.chars_end - prev.chars_end) as f64;
        }
        prev = mark;
    }
    prev.chars_end as f64
}

/// Where `text` breaks into display lines of at most `width` columns, built
/// incrementally as text is appended (re-wrapping only the last, possibly
/// incomplete, line), so long documents never get re-wrapped per frame.
#[derive(Default)]
struct Lines {
    width: usize,
    /// Start index of every line; the last one may still grow.
    starts: Vec<usize>,
}

impl Lines {
    /// Brings the line breaks up to date with `text` at `width` (a resize re-wraps).
    fn update(&mut self, text: &[char], width: usize) {
        if width != self.width || self.starts.is_empty() {
            self.width = width;
            self.starts = vec![0];
        }
        while let Some(next) = next_break(text, *self.starts.last().unwrap_or(&0), width) {
            self.starts.push(next);
        }
    }

    /// The `[start, end)` range of the line containing `cursor`.
    fn line_at(&self, text: &[char], cursor: usize) -> (usize, usize) {
        let i = self
            .starts
            .partition_point(|&s| s <= cursor)
            .saturating_sub(1);
        let start = self.starts.get(i).copied().unwrap_or(0);
        let end = self.starts.get(i + 1).copied().unwrap_or(text.len());
        (start, end)
    }
}

/// Where the line starting at `start` ends (the next line's start): after a
/// paragraph break, else after the last space that fits in `width`, else a
/// hard break at `width`. `None` if the rest fits, i.e. it's the last line.
fn next_break(text: &[char], start: usize, width: usize) -> Option<usize> {
    let width = width.max(1);
    let window = &text[start..text.len().min(start + width + 1)];
    if let Some(i) = window
        .iter()
        .take(width)
        .position(|&c| c == PARAGRAPH_BREAK)
    {
        return Some(start + i + 1);
    }
    if window.len() <= width {
        return None;
    }
    // the char just past the window may be a space, letting a full-width word fit
    match window.iter().rposition(|&c| c == ' ') {
        Some(i) if i > 0 => Some(start + i + 1),
        _ => Some(start + width),
    }
}

/// Renders `text[start..end]` with the part before `cursor` (spoken) in
/// normal brightness and the rest dimmed; trailing spaces/breaks dropped.
fn render_line(text: &[char], (start, end): (usize, usize), cursor: usize) -> String {
    let line: String = text[start..end].iter().collect();
    let line = line.trim_end();
    let split = line
        .char_indices()
        .nth(cursor.saturating_sub(start))
        .map_or(line.len(), |(i, _)| i);
    let (spoken, upcoming) = line.split_at(split);
    // for_stderr: dim based on whether stderr (not stdout) is a terminal
    format!("{spoken}{}", style(upcoming).for_stderr().dim())
}

/// A smooth playback position in samples. The played-samples counter jumps
/// in blocks as the audio device pulls buffers, which makes the
/// highlight stutter; this advances with the wall clock instead, nudged towards the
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
    /// Speech being played: bar, times and the current line.
    Playback,
    /// A WAV being written: bar of text synthesised so far.
    Synthesis,
}

/// The on-screen display. Hidden (every method a no-op) unless enabled and
/// stderr is a terminal, so pipes and scripts see no escape codes.
pub struct Display {
    bar: ProgressBar,
    track: Arc<Track>,
    mode: Mode,
    clock: RefCell<Clock>,
    /// What's on screen (line, bar position, prefix), to skip no-op redraws.
    shown: RefCell<(String, u64, String)>,
    lines: RefCell<Lines>,
}

impl Display {
    /// Creates the display; `total_chars` estimates the display text's final length.
    pub fn new(track: Arc<Track>, total_chars: usize, mode: Mode, enabled: bool) -> Self {
        let bar = if enabled && io::stderr().is_terminal() {
            let template = match mode {
                Mode::Playback => "{wide_bar} {percent:>3}%  {prefix}\n{msg}",
                Mode::Synthesis => "{wide_bar} {percent:>3}%  {prefix}",
            };
            let bar = ProgressBar::with_draw_target(
                Some(total_chars as u64),
                ProgressDrawTarget::stderr_with_hz(REDRAW_HZ),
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
            clock: RefCell::new(Clock::new(Instant::now())),
            shown: RefCell::default(),
            lines: RefCell::default(),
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
        let counter = self.track.played.load(Ordering::Relaxed);
        let played = self.clock.borrow_mut().advance(counter, Instant::now()) as u64;
        let inner = self.track.inner.lock().expect("track lock poisoned");
        let position = char_position(&inner.marks, played);
        let elapsed = played as f64 / f64::from(SAMPLE_RATE);
        let total = self.bar.length().unwrap_or(1).max(1) as f64;
        // estimate the total from the speaking rate so far, once it's settled
        let estimate = if position > 50.0 && elapsed > 2.0 {
            format!(" / ~{}", minutes(elapsed * total / position))
        } else {
            String::new()
        };
        let width = Term::stderr().size().1 as usize;
        let mut lines = self.lines.borrow_mut();
        lines.update(&inner.text, width);
        let cursor = position as usize;
        let message = render_line(&inner.text, lines.line_at(&inner.text, cursor), cursor);
        drop(lines);
        drop(inner);
        let bar_position = (position as u64).min(total as u64);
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
    use super::{
        CLOCK_LEAD, Clock, Lines, Mark, STALL, Track, char_position, minutes, render_line,
    };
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
    }

    /// Positions interpolate within chunks and clamp at the end.
    #[test]
    fn interpolation() {
        let track = Track::default();
        track.add_chunk("abcd", false, 100); // 5 chars incl. space
        track.add_chunk("efgh", true, 300); // 4 + paragraph break
        let marks: Vec<Mark> = track.inner.lock().unwrap().marks.clone();
        assert!((char_position(&marks, 0) - 0.0).abs() < 1e-9);
        assert!((char_position(&marks, 50) - 2.5).abs() < 1e-9);
        assert!((char_position(&marks, 100) - 5.0).abs() < 1e-9);
        assert_eq!(char_position(&marks, 10_000), marks[1].chars_end as f64);
        assert_eq!(track.synthesized_chars(), 5 + 5);
    }

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    /// Word wrap: breaks at spaces, paragraph breaks always break, long words
    /// hard-break, and the last line stays open.
    #[test]
    fn wrapping() {
        let text = chars("the quick brown fox\njumps over supercalifragilistic");
        let mut lines = Lines::default();
        lines.update(&text, 10);
        let rendered: Vec<String> = lines
            .starts
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let end = lines.starts.get(i + 1).copied().unwrap_or(text.len());
                text[s..end]
                    .iter()
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
            })
            .collect();
        assert_eq!(
            rendered,
            [
                "the quick",
                "brown fox",
                "jumps over",
                "supercalif",
                "ragilistic"
            ]
        );
        assert_eq!(lines.line_at(&text, 12), (10, 20));
    }

    /// Appending text extends the wrap identically to wrapping it all at once.
    #[test]
    fn wrapping_incremental() {
        let full = chars("one two three four five six seven eight nine ten\neleven twelve");
        let mut whole = Lines::default();
        whole.update(&full, 12);
        let mut parts = Lines::default();
        for n in [5, 17, 30, 49, full.len()] {
            parts.update(&full[..n], 12);
        }
        assert_eq!(parts.starts, whole.starts);
        // a resize re-wraps from scratch
        parts.update(&full, 30);
        assert_ne!(parts.starts, whole.starts);
    }

    /// The spoken part is plain, the rest dimmed; trailing break dropped.
    #[test]
    fn rendering() {
        console::set_colors_enabled_stderr(true);
        let text = chars("hello world\nnext");
        let line = render_line(&text, (0, 12), 6);
        assert_eq!(console::strip_ansi_codes(&line), "hello world");
        assert!(line.starts_with("hello "), "{line:?}");
        assert_ne!(line, "hello world", "upcoming part should be styled");
        assert_eq!(minutes(125.9), "2:05");
    }
}
