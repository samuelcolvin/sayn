//! Audio output: streaming playback of synthesised chunks as they arrive, or
//! a WAV file. Samples are mono f32 at [`kokoro::SAMPLE_RATE`].
use anyhow::{Result, anyhow};
use rodio::buffer::SamplesBuffer;
use rodio::{OutputStreamBuilder, Sink};
use std::fs;
use std::path::Path;
use std::sync::mpsc::Receiver;

use crate::kokoro::SAMPLE_RATE;

/// `ms` milliseconds of silence, appended after paragraphs.
pub fn silence(ms: u32) -> Vec<f32> {
    vec![0.0; (SAMPLE_RATE * ms / 1000) as usize]
}

/// Plays chunks from `chunks` gaplessly as they arrive (synthesis runs ahead
/// on another thread), returning once everything has played. A synthesis
/// error stops playback and is returned.
pub fn play(chunks: &Receiver<Result<Vec<f32>>>) -> Result<()> {
    let mut stream = OutputStreamBuilder::open_default_stream()?;
    stream.log_on_drop(false);
    let sink = Sink::connect_new(stream.mixer());
    for chunk in chunks {
        match chunk {
            Ok(samples) => sink.append(SamplesBuffer::new(1, SAMPLE_RATE, samples)),
            Err(err) => {
                sink.stop();
                return Err(err);
            }
        }
    }
    sink.sleep_until_end();
    Ok(())
}

/// Collects every chunk and writes them to `path` as a 16-bit PCM WAV.
pub fn write_wav(path: &Path, chunks: &Receiver<Result<Vec<f32>>>) -> Result<()> {
    let mut samples = Vec::new();
    for chunk in chunks {
        samples.extend(chunk?);
    }
    fs::write(path, wav_bytes(&samples)?)
        .map_err(|err| anyhow!("writing {}: {err}", path.display()))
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
