//! Audio output: streaming playback of synthesised chunks as they arrive, or
//! a WAV file, both reporting progress. Samples are mono f32 at [`kokoro::SAMPLE_RATE`].
use anyhow::{Result, anyhow};
use rodio::buffer::SamplesBuffer;
use rodio::{ChannelCount, OutputStreamBuilder, SampleRate, Sink, Source};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::thread;
use std::time::Duration;

use crate::kokoro::SAMPLE_RATE;

/// `ms` milliseconds of silence, appended after paragraphs.
pub fn silence(ms: u32) -> Vec<f32> {
    vec![0.0; (SAMPLE_RATE * ms / 1000) as usize]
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
    use super::{silence, wav_bytes};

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
}
