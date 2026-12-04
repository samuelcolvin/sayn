//! Phonon synthesis on Gradium's pure-Rust `ptts` runtime.
//!
//! [`ensure_files`] downloads the checkpoint and voice on first use (our own
//! downloader, so every file is checked against compiled-in SHA-256s);
//! [`Phonon`] then loads the model once and synthesises any number of chunks.
use anyhow::{Context, Result, anyhow, bail};
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::plan::MAX_FIT_TOKENS;
use ptts::preprocess::{Lang, Normalize};
use ptts::synth::{DeviceKind, Quant, Session, SpeechOptions};
use ptts::tts_model::MAX_TOKENS_PER_CHUNK;
use reqwest::blocking::{Client, Response};
use reqwest::redirect::Policy;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

use crate::audio;
use crate::config::{DEFAULT_REPO, DEFAULT_REVISION, ModelSource, Settings};

/// Output sample rate of the model, mono.
pub const SAMPLE_RATE: u32 = 24_000;

/// Text tokens per chunk `text::Packer` aims for: ptts's own grouping target.
pub const TARGET_TOKENS: usize = MAX_TOKENS_PER_CHUNK;

/// Text tokens above which a sentence is split: past this the model skips words.
pub const MAX_TOKENS: usize = MAX_FIT_TOKENS;

/// Hugging Face repo holding the voice files the embedded catalog lists.
const VOICES_REPO: &str = "gradium/phonon-voices";
/// Pinned like [`DEFAULT_REVISION`]; must match the embedded `voices.jsonl`.
const VOICES_REVISION: &str = "da6c9ec0d47be8df5c87c730a3aa97187f3229c3";

/// Voice name meaning the checkpoint's own `default-voice.safetensors`.
pub const CHECKPOINT_VOICE: &str = "default";

/// One voice of the catalog.
#[derive(Debug, Deserialize)]
pub struct Voice {
    pub name: String,
    /// Path of the voice file in [`VOICES_REPO`].
    pub filename: String,
    /// Language code, e.g. `en`; `None` for nothing in particular.
    pub language: Option<String>,
    /// e.g. `en-gb`, or `characters` for the character voices.
    pub locale: Option<String>,
    pub gender: Option<String>,
    pub description: Option<String>,
}

/// Gradium's voice catalog (`voices.jsonl` from [`VOICES_REPO`]), embedded so
/// `--list-voices` works offline and voice files are checksummed.
pub static VOICES: LazyLock<Vec<Voice>> = LazyLock::new(|| {
    include_str!("voices.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).expect("embedded voices.jsonl is valid"))
        .collect()
});

/// The catalog voice called `name`, ignoring case.
pub fn find_voice(name: &str) -> Option<&'static Voice> {
    VOICES.iter().find(|v| v.name.eq_ignore_ascii_case(name))
}

/// Local paths of the checkpoint directory and voice file, guaranteed to exist.
pub struct ModelFiles {
    pub dir: PathBuf,
    pub voice: PathBuf,
}

/// Weights file in a checkpoint for `quant` (only the three Gradium publishes).
pub fn weights_file(quant: Quant) -> &'static str {
    match quant {
        Quant::Q80 => "model.q8.gguf",
        Quant::Q4k => "model.q4k.gguf",
        _ => "model.safetensors",
    }
}

/// Returns the checkpoint and voice for `settings`, downloading whichever
/// files are missing (with a progress line on stderr). Cached per repo and
/// revision, so changing either in config never reuses stale files.
pub fn ensure_files(settings: &Settings) -> Result<ModelFiles> {
    let model_dir = |repo: &str, revision: &str| {
        settings
            .cache_dir
            .join(repo.replace('/', "--"))
            .join(revision)
    };
    let dir = match &settings.model {
        ModelSource::Dir(dir) => {
            if !dir.join("config.json").exists() {
                bail!("no Phonon checkpoint (config.json) in {}", dir.display());
            }
            dir.clone()
        }
        ModelSource::Hub => {
            let dir = model_dir(&settings.repo, &settings.revision);
            for file in [
                "config.json",
                "tokenizer.json",
                weights_file(settings.quant),
            ] {
                fetch(&settings.repo, &settings.revision, file, &dir)?;
            }
            dir
        }
    };
    let voice = if settings.voice == CHECKPOINT_VOICE {
        let path = dir.join("default-voice.safetensors");
        match &settings.model {
            ModelSource::Hub => {
                fetch(
                    &settings.repo,
                    &settings.revision,
                    "default-voice.safetensors",
                    &dir,
                )?;
            }
            ModelSource::Dir(_) if !path.exists() => {
                bail!("{} has no default-voice.safetensors", dir.display());
            }
            ModelSource::Dir(_) => {}
        }
        path
    } else {
        let voice = find_voice(&settings.voice)
            .ok_or_else(|| anyhow!("unknown voice {:?} (see --list-voices)", settings.voice))?;
        let voices_dir = model_dir(VOICES_REPO, VOICES_REVISION);
        fetch(VOICES_REPO, VOICES_REVISION, &voice.filename, &voices_dir)?;
        voices_dir.join(&voice.filename)
    };
    Ok(ModelFiles { dir, voice })
}

/// Downloads `file` from `repo` at `revision` into `dir` unless already there.
fn fetch(repo: &str, revision: &str, file: &str, dir: &Path) -> Result<()> {
    let dest = dir.join(file);
    if dest.exists() {
        return Ok(());
    }
    let parent = dest.parent().unwrap_or(dir);
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    download(repo, revision, file, &dest)
}

/// Downloads `file` to `dest` via a `.part` file renamed on success, so an
/// interrupted download never looks complete. The SHA-256 is checked against
/// [`expected_sha256`] while streaming; on a mismatch the file is deleted.
/// Anonymous: a stale HF token would 401.
fn download(repo: &str, revision: &str, file: &str, dest: &Path) -> Result<()> {
    let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{file}");
    let expected = expected_sha256(repo, revision, file, &url)?;
    eprint!("downloading {file}… ");
    let _ = io::stderr().flush();
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_mins(30))
        .build()?;
    let mut response = client
        .get(&url)
        .send()
        .and_then(Response::error_for_status)
        .with_context(|| format!("downloading {url}"))?;
    let part = dest.with_extension("part");
    let mut out = HashingWriter {
        inner: fs::File::create(&part)?,
        hasher: Sha256::new(),
    };
    let bytes = response.copy_to(&mut out)?;
    let actual = hex(&out.hasher.finalize());
    drop(out.inner);
    match expected {
        Some(expected) if expected != actual => {
            let _ = fs::remove_file(&part);
            bail!("checksum mismatch for {file}: expected sha256 {expected}, got {actual}");
        }
        Some(_) => {}
        None => eprint!("(no checksum published, not verified) "),
    }
    fs::rename(&part, dest)?;
    eprintln!("{:.1} MB", bytes as f64 / 1e6);
    Ok(())
}

/// SHA-256 per `<repo>/<file>` for the pinned model and voice revisions,
/// embedded at build time so a compromised server can't swap files.
static CHECKSUMS: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    include_str!("checksums.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once("  ").map(|(sha, path)| (path, sha)))
        .collect()
});

/// The SHA-256 `file` must have: from [`CHECKSUMS`] for the pinned revisions,
/// otherwise the `X-Linked-ETag` Hugging Face sends for LFS files (integrity
/// only: it comes from the same server as the file). `None` if neither is
/// available, e.g. `config.json` in a custom repo.
fn expected_sha256(repo: &str, revision: &str, file: &str, url: &str) -> Result<Option<String>> {
    let pinned = (repo == DEFAULT_REPO && revision == DEFAULT_REVISION)
        || (repo == VOICES_REPO && revision == VOICES_REVISION);
    if pinned {
        return Ok(CHECKSUMS
            .get(format!("{repo}/{file}").as_str())
            .map(|sha| (*sha).to_owned()));
    }
    // the header is on the redirect to the CDN, so don't follow it
    let client = Client::builder()
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .build()?;
    let response = client.head(url).send()?;
    Ok(response
        .headers()
        .get("x-linked-etag")
        .and_then(|value| value.to_str().ok())
        .map(|etag| etag.trim_matches('"').to_ascii_lowercase())
        .filter(|etag| etag.len() == 64 && etag.chars().all(|c| c.is_ascii_hexdigit())))
}

/// Writes through to `inner` while hashing everything written.
struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Lowercase hex encoding, as `shasum` prints.
fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

/// ptts's normalisation for `lang` (e.g. `en-gb` → English): folds characters
/// the model never saw and spells out symbols. Off for languages it lacks.
pub fn normalization(lang: &str) -> Normalize {
    lang.split('-')
        .next()
        .and_then(|code| code.parse::<Lang>().ok())
        .map_or(Normalize::OFF, Normalize::for_lang)
}

/// A loaded model primed with one voice. Load once (well under a second) and
/// call [`Phonon::synthesize`] per chunk; one generation at a time.
pub struct Phonon {
    session: Session,
    speed: f32,
}

impl Phonon {
    /// Loads the checkpoint and voice in `files` on the CPU, normalising text
    /// as `lang` and speaking at `speed` (1.0 = normal).
    pub fn load(files: &ModelFiles, quant: Quant, lang: &str, speed: f32) -> Result<Self> {
        let checkpoint = Checkpoint::resolve(
            &files.dir,
            ResolveOptions {
                quant,
                weights: Some(weights_file(quant)),
            },
        )
        .with_context(|| format!("loading {}", files.dir.display()))?;
        let synth = checkpoint
            .builder(normalization(lang))
            .device(DeviceKind::Cpu)
            .add_voice("voice", &files.voice)
            .voice("voice")
            // our chunks are already grouped, so let ptts take whole sentences up to its limit
            .max_tokens_per_chunk(MAX_TOKENS)
            .build()
            .context("loading the model")?;
        let session = synth.session_default(&SpeechOptions::default())?;
        Ok(Self { session, speed })
    }

    /// Number of text tokens in `text`, for packing chunks. Counts the text as
    /// given, before ptts's normalisation, so it's approximate.
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.session.tokenize(text)?.len())
    }

    /// Synthesises `text`, returning mono f32 samples at [`SAMPLE_RATE`].
    pub fn synthesize(&self, text: &str) -> Result<Vec<f32>> {
        let samples = self.session.say(text)?;
        Ok(audio::time_stretch(&samples, self.speed))
    }
}

#[cfg(test)]
mod tests {
    use super::{CHECKSUMS, HashingWriter, VOICES, find_voice, hex, normalization};
    use crate::config::DEFAULT_VOICE;
    use sha2::{Digest, Sha256};
    use std::io::Write;

    /// Every catalog voice and every model file has an embedded checksum.
    #[test]
    fn checksums_cover_voices() {
        assert_eq!(VOICES.len(), 102);
        assert_eq!(CHECKSUMS.len(), 108);
        for voice in VOICES.iter() {
            let key = format!("gradium/phonon-voices/{}", voice.filename);
            assert!(CHECKSUMS.contains_key(key.as_str()), "{}", voice.name);
        }
        assert!(CHECKSUMS.contains_key("gradium/phonon-31m-en/model.q8.gguf"));
        assert!(CHECKSUMS.values().all(|sha| sha.len() == 64));
    }

    /// Voice lookup ignores case; the default voice exists.
    #[test]
    fn voices() {
        assert_eq!(
            find_voice("bryony").unwrap().locale.as_deref(),
            Some("en-gb")
        );
        assert!(find_voice(DEFAULT_VOICE).is_some());
        assert!(find_voice("nobody").is_none());
    }

    /// Locale suffixes are dropped; unknown languages turn normalisation off.
    #[test]
    fn normalization_lang() {
        assert_eq!(normalization("en-gb").as_str(), "en");
        assert_eq!(normalization("zh").as_str(), "none");
    }

    /// The writer hashes exactly what it writes.
    #[test]
    fn hashing_writer() {
        let mut w = HashingWriter {
            inner: Vec::new(),
            hasher: Sha256::new(),
        };
        w.write_all(b"abc").unwrap();
        assert_eq!(w.inner, b"abc");
        let sha = hex(&w.hasher.finalize());
        assert_eq!(
            sha,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
