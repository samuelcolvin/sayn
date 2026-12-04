//! Audio output: streaming playback of synthesised chunks as they arrive, or
//! a WAV file, both reporting progress, plus pitch-preserving speed changes.
//! Samples are mono f32 at [`SAMPLE_RATE`].
use anyhow::{Result, anyhow};
use rodio::buffer::SamplesBuffer;
use rodio::{ChannelCount, OutputStreamBuilder, SampleRate, Sink, Source};
use std::f32::consts::TAU;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::thread;
use std::time::Duration;

use crate::phonon::SAMPLE_RATE;

/// `ms` milliseconds of silence, appended after paragraphs.
pub fn silence(ms: u32) -> Vec<f32> {
    vec![0.0; (SAMPLE_RATE * ms / 1000) as usize]
}

/// WSOLA frame length: 40 ms, long enough to hold a couple of pitch periods.
const FRAME: usize = 960;
/// Output hop between frames: half a frame, where Hann windows sum to one.
const HOP: usize = FRAME / 2;
/// How far either side of its ideal position a frame may move to line up.
const TOLERANCE: usize = 240;

/// Changes the speed of speech by `speed` (2.0 = twice as fast) without
/// changing its pitch, by WSOLA: overlap-adding windowed frames read at
/// `speed` times the output rate, each nudged to best continue the previous
/// one. Phonon has no speed control of its own. Returns `samples` as-is at 1.0.
pub fn time_stretch(samples: &[f32], speed: f32) -> Vec<f32> {
    if (speed - 1.0).abs() < 1e-3 || samples.len() < FRAME + 2 * TOLERANCE {
        return samples.to_vec();
    }
    let window: Vec<f32> = (0..FRAME)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / FRAME as f32).cos())
        .collect();
    let frames = ((samples.len() - FRAME) as f32 / (HOP as f32 * speed)) as usize + 1;
    let mut out = vec![0.0; (frames - 1) * HOP + FRAME];
    let mut weight = vec![0.0; out.len()];
    // start of the previous frame in `samples`
    let mut prev = 0;
    for k in 0..frames {
        let ideal = (k as f32 * HOP as f32 * speed) as usize;
        let start = if k == 0 {
            0
        } else {
            // what would naturally follow the previous frame, to line up against
            let natural = (prev + HOP).min(samples.len() - FRAME);
            let lo = ideal.saturating_sub(TOLERANCE);
            let hi = (ideal + TOLERANCE).min(samples.len() - FRAME);
            let score = |pos: usize| -> f32 {
                samples[pos..pos + HOP]
                    .iter()
                    .zip(&samples[natural..natural + HOP])
                    .map(|(a, b)| a * b)
                    .sum()
            };
            (lo..=hi.max(lo))
                .max_by(|&a, &b| score(a).total_cmp(&score(b)))
                .unwrap_or(ideal)
        };
        for (i, w) in window.iter().enumerate() {
            out[k * HOP + i] += samples[start + i] * w;
            weight[k * HOP + i] += w;
        }
        prev = start;
    }
    for (sample, w) in out.iter_mut().zip(&weight) {
        if *w > 1e-3 {
            *sample /= w;
        }
    }
    out
}

/// How often playback redraws the progress display while waiting.
const TICK: Duration = Duration::from_millis(4);

/// Plays chunks from `chunks` gaplessly as they arrive (synthesis runs ahead
/// on another thread), adding each played sample to `played` and calling
/// `tick` every few ms to redraw progress (a no-op unless something changed). Returns once everything has
/// played; a synthesis error stops playback and is returned.
pub fn play(
    chunks: &Receiver<Result<Vec<f32>>>,
    played: &Arc<AtomicU64>,
    tick: impl Fn(),
) -> Result<()> {
    let mut stream = OutputStreamBuilder::open_default_stream()?;
    stream.log_on_drop(false);
    let sink = Sink::connect_new(stream.mixer());
    loop {
        match chunks.try_recv() {
            Ok(Ok(samples)) => {
                let source = SamplesBuffer::new(1, SAMPLE_RATE, samples);
                sink.append(Counted {
                    inner: source,
                    played: Arc::clone(played),
                });
                continue;
            }
            Ok(Err(err)) => {
                sink.stop();
                return Err(err);
            }
            // all chunks queued: done once they've played
            Err(TryRecvError::Disconnected) if sink.empty() => break,
            Err(_) => {}
        }
        tick();
        thread::sleep(TICK);
    }
    Ok(())
}

/// Collects every chunk and writes them to `path` as a 16-bit PCM WAV,
/// calling `tick` after each chunk to redraw progress.
pub fn write_wav(path: &Path, chunks: &Receiver<Result<Vec<f32>>>, tick: impl Fn()) -> Result<()> {
    let mut samples = Vec::new();
    for chunk in chunks {
        samples.extend(chunk?);
        tick();
    }
    fs::write(path, wav_bytes(&samples)?)
        .map_err(|err| anyhow!("writing {}: {err}", path.display()))
}

/// A source that counts the samples pulled from it, i.e. played, so progress
/// can follow what's actually been heard rather than what's been synthesised.
struct Counted<S> {
    inner: S,
    played: Arc<AtomicU64>,
}

impl<S: Iterator<Item = f32>> Iterator for Counted<S> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        let sample = self.inner.next()?;
        self.played.fetch_add(1, Ordering::Relaxed);
        Some(sample)
    }
}

impl<S: Source> Source for Counted<S> {
    fn current_span_len(&self) -> Option<usize> {
        self.inner.current_span_len()
    }

    fn channels(&self) -> ChannelCount {
        self.inner.channels()
    }

    fn sample_rate(&self) -> SampleRate {
        self.inner.sample_rate()
    }

    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }
}

/// Encodes mono f32 samples as a 16-bit PCM WAV file.
fn wav_bytes(samples: &[f32]) -> Result<Vec<u8>> {
    let data_len = u32::try_from(samples.len() * 2)?;
    let mut wav = Vec::with_capacity(44 + samples.len() * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        wav.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    Ok(wav)
}

#[cfg(test)]
mod tests {
    use super::{TAU, silence, time_stretch, wav_bytes};

    /// Header sizes match the sample count; samples are clamped.
    #[test]
    fn wav_header() {
        let wav = wav_bytes(&[0.0, 1.0, -2.0]).unwrap();
        assert_eq!(wav.len(), 44 + 6);
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 6);
        assert_eq!(i16::from_le_bytes([wav[46], wav[47]]), 32767);
        assert_eq!(i16::from_le_bytes([wav[48], wav[49]]), -32767);
        assert_eq!(silence(500).len(), 12_000);
    }

    /// Stretching scales the length and keeps a tone's pitch (zero crossings
    /// per second); 1.0 is a no-op.
    #[test]
    fn stretch() {
        let tone: Vec<f32> = (0..24_000)
            .map(|i| (TAU * 200.0 * i as f32 / 24_000.0).sin())
            .collect();
        assert_eq!(time_stretch(&tone, 1.0), tone);
        let crossings = |s: &[f32]| s.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        for speed in [0.5, 1.5, 2.0] {
            let out = time_stretch(&tone, speed);
            let expected = 24_000.0 / speed;
            assert!(
                (out.len() as f32 - expected).abs() < 1_000.0,
                "{speed}: {}",
                out.len()
            );
            // 200 Hz for out.len() samples
            let want = 200.0 * out.len() as f32 / 24_000.0;
            let got = crossings(&out) as f32;
            assert!((got - want).abs() < want * 0.05, "{speed}: {got} vs {want}");
        }
    }
}
