//! Kokoro-82M synthesis on ONNX Runtime, with `any-tts`'s pure-Rust phonemizer.
//!
//! [`ensure_files`] downloads the model and voice pack on first use; [`Kokoro`]
//! then loads the model once and synthesises any number of chunks of
//! phoneme tokens (at most [`MAX_TOKENS`] each — see `text::Packer`).
use any_tts::models::kokoro::phonemizer::phonemize;
use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use reqwest::blocking::{Client, Response};
use reqwest::redirect::Policy;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

use crate::config::{DEFAULT_REPO, DEFAULT_REVISION, ModelSource, Settings};

/// Output sample rate of the model, mono.
pub const SAMPLE_RATE: u32 = 24_000;

/// Kokoro's context limit in phoneme tokens, excluding the two pad tokens.
pub const MAX_TOKENS: usize = 510;

/// Width of one style vector in a voice pack.
const STYLE_DIM: usize = 256;

/// Phoneme symbol -> token id, copied from `hexgrad/Kokoro-82M`'s config.json
/// (tiny, and fixed for every Kokoro v1.0 export, so embedded).
static VOCAB: LazyLock<HashMap<String, u32>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("kokoro_vocab.json")).expect("embedded vocab is valid JSON")
});

/// Local paths of the model and voice pack, guaranteed to exist.
pub struct ModelFiles {
    pub model: PathBuf,
    pub voice: PathBuf,
}

/// Returns the model and voice files for `settings`, downloading whichever
/// are missing (with a progress line on stderr). Cached per repo and
/// revision, so changing either in config never reuses stale files.
pub fn ensure_files(settings: &Settings) -> Result<ModelFiles> {
    let dir = settings
        .cache_dir
        .join(settings.repo.replace('/', "--"))
        .join(&settings.revision);
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let model = match &settings.model {
        ModelSource::Path(path) => {
            if !path.exists() {
                bail!("model file {} not found", path.display());
            }
            path.clone()
        }
        ModelSource::Variant(name) => {
            let path = dir.join(format!("{name}.onnx"));
            if !path.exists() {
                download(settings, &format!("onnx/{name}.onnx"), &path)?;
            }
            path
        }
    };
    let voice = dir.join(format!("{}.bin", settings.voice));
    if !voice.exists() {
        download(settings, &format!("voices/{}.bin", settings.voice), &voice)?;
    }
    Ok(ModelFiles { model, voice })
}

/// Downloads `file` from the configured repo/revision to `dest` via a `.part`
/// file renamed on success, so an interrupted download never looks complete.
/// The SHA-256 is checked against [`expected_sha256`] while streaming; on a
/// mismatch the file is deleted. Anonymous: a stale HF token would 401.
fn download(settings: &Settings, file: &str, dest: &Path) -> Result<()> {
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{file}",
        settings.repo, settings.revision
    );
    let expected = expected_sha256(settings, file, &url)?;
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
        .with_context(|| format!("downloading {url} (check the model/voice name)"))?;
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

/// SHA-256 of `file` (a repo-relative path) for the default repo and
/// revision, embedded at build time so a compromised server can't swap files.
static CHECKSUMS: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    include_str!("checksums.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once("  ").map(|(sha, path)| (path, sha)))
        .collect()
});

/// The SHA-256 `file` must have: from [`CHECKSUMS`] for the default repo and
/// revision, otherwise the `X-Linked-ETag` Hugging Face sends for LFS files
/// (integrity only: it comes from the same server as the file). `None` if
/// neither is available, e.g. a non-LFS file in a custom repo.
fn expected_sha256(settings: &Settings, file: &str, url: &str) -> Result<Option<String>> {
    if settings.repo == DEFAULT_REPO && settings.revision == DEFAULT_REVISION {
        return Ok(CHECKSUMS.get(file).map(|sha| (*sha).to_owned()));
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

/// Kokoro's phoneme string for `text` in `lang` (what `--print-phonemes`
/// shows). Errors on text with nothing speakable (e.g. only punctuation).
pub fn phonemes(text: &str, lang: &str) -> Result<String> {
    Ok(phonemize(text, lang, &VOCAB)?)
}

/// Phonemises `text` in `lang` and maps the phonemes to Kokoro token ids.
/// Not truncated: callers split anything over [`MAX_TOKENS`].
pub fn token_ids(text: &str, lang: &str) -> Result<Vec<i64>> {
    Ok(phonemes(text, lang)?
        .chars()
        .filter_map(|c| {
            VOCAB
                .get(c.encode_utf8(&mut [0; 4]) as &str)
                .map(|&id| i64::from(id))
        })
        .collect())
}

/// A loaded model plus voice pack. Load once (~0.2-0.5s) and call
/// [`Kokoro::synthesize`] per chunk; holds a few hundred MB while alive.
pub struct Kokoro {
    session: Session,
    /// Voice pack: f32 `[rows, 256]`, one style vector per utterance length.
    styles: Vec<f32>,
}

impl Kokoro {
    /// Loads the model and voice pack from `files`.
    pub fn load(files: &ModelFiles) -> Result<Self> {
        let session = Session::builder()?
            .commit_from_file(&files.model)
            .with_context(|| format!("loading {}", files.model.display()))?;
        let bytes =
            fs::read(&files.voice).with_context(|| format!("reading {}", files.voice.display()))?;
        let styles: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if styles.len() < STYLE_DIM {
            bail!("voice pack {} is empty or truncated", files.voice.display());
        }
        Ok(Self { session, styles })
    }

    /// Synthesises up to [`MAX_TOKENS`] phoneme tokens at `speed` (1.0 =
    /// normal), returning mono f32 samples at [`SAMPLE_RATE`].
    pub fn synthesize(&mut self, ids: &[i64], speed: f32) -> Result<Vec<f32>> {
        if ids.is_empty() || ids.len() > MAX_TOKENS {
            bail!("chunk has {} tokens, expected 1..={MAX_TOKENS}", ids.len());
        }
        // the voice pack has a style vector per utterance length
        let rows = self.styles.len() / STYLE_DIM;
        let row = ids.len().min(rows - 1);
        let style = self.styles[row * STYLE_DIM..(row + 1) * STYLE_DIM].to_vec();
        // Kokoro expects a pad token (0) either side of the phonemes.
        let mut input_ids = Vec::with_capacity(ids.len() + 2);
        input_ids.push(0);
        input_ids.extend_from_slice(ids);
        input_ids.push(0);
        // Inputs are positional: input_ids [1, n] i64, style [1, 256] f32, speed [1] f32.
        let outputs = self.session.run(ort::inputs![
            Tensor::<i64>::from_array(([1usize, input_ids.len()], input_ids))?,
            Tensor::<f32>::from_array(([1usize, STYLE_DIM], style))?,
            Tensor::<f32>::from_array(([1usize], vec![speed]))?,
        ])?;
        let (_, audio) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(audio.to_vec())
    }
}

/// Every voice in the pinned Kokoro v1.0 repo, by language code prefix.
pub const VOICES: &[(&str, &[&str])] = &[
    (
        "American English (a)",
        &[
            "af_alloy",
            "af_aoede",
            "af_bella",
            "af_heart",
            "af_jessica",
            "af_kore",
            "af_nicole",
            "af_nova",
            "af_river",
            "af_sarah",
            "af_sky",
            "am_adam",
            "am_echo",
            "am_eric",
            "am_fenrir",
            "am_liam",
            "am_michael",
            "am_onyx",
            "am_puck",
            "am_santa",
        ],
    ),
    (
        "British English (b)",
        &[
            "bf_alice",
            "bf_emma",
            "bf_isabella",
            "bf_lily",
            "bm_daniel",
            "bm_fable",
            "bm_george",
            "bm_lewis",
        ],
    ),
    ("Spanish (e)", &["ef_dora", "em_alex", "em_santa"]),
    ("French (f)", &["ff_siwis"]),
    ("Hindi (h)", &["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]),
    ("Italian (i)", &["if_sara", "im_nicola"]),
    (
        "Japanese (j)",
        &[
            "jf_alpha",
            "jf_gongitsune",
            "jf_nezumi",
            "jf_tebukuro",
            "jm_kumo",
        ],
    ),
    ("Portuguese (p)", &["pf_dora", "pm_alex", "pm_santa"]),
    (
        "Mandarin (z)",
        &[
            "zf_xiaobei",
            "zf_xiaoni",
            "zf_xiaoxiao",
            "zf_xiaoyi",
            "zm_yunjian",
            "zm_yunxi",
            "zm_yunxia",
            "zm_yunyang",
        ],
    ),
];

#[cfg(test)]
mod tests {
    use super::{CHECKSUMS, HashingWriter, VOCAB, VOICES, hex, token_ids};
    use sha2::{Digest, Sha256};
    use std::io::Write;

    /// Every listed voice and the default model have an embedded checksum.
    #[test]
    fn checksums_cover_voices() {
        assert_eq!(CHECKSUMS.len(), 63);
        assert!(CHECKSUMS.contains_key("onnx/model_quantized.onnx"));
        for voice in VOICES.iter().flat_map(|(_, voices)| voices.iter()) {
            assert!(
                CHECKSUMS.contains_key(format!("voices/{voice}.bin").as_str()),
                "{voice}"
            );
        }
        assert!(CHECKSUMS.values().all(|sha| sha.len() == 64));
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

    /// The embedded vocab covers the British phonemizer's output.
    #[test]
    fn token_ids_british() {
        assert_eq!(VOCAB.len(), 114);
        let ids = token_ids("Your call with Alice is starting now.", "en-gb").unwrap();
        assert!(ids.len() > 20, "{ids:?}");
        assert!(ids.iter().all(|&id| id > 0));
    }

    /// Nothing speakable is an error, which the chunker treats as "skip".
    #[test]
    fn token_ids_unspeakable() {
        assert!(token_ids("—", "en-gb").is_err());
    }
}
