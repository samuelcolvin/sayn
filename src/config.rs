//! Settings: built-in defaults, overridden by the TOML config file, overridden
//! by command-line flags. [`Settings::resolve`] is the single place that merges them.
use anyhow::{Context, Result, bail};
use clap::Args;
use ptts::synth::Quant;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::phonon;

/// Voice used when neither the config nor the CLI sets one: young British female.
pub const DEFAULT_VOICE: &str = "Freya";
/// 8-bit weights, 65 MB: what Gradium benchmarks and recommends for CPUs.
pub const DEFAULT_QUANT: &str = "q8";
/// Source lines shown under the progress bar while reading.
pub const DEFAULT_PREVIEW_LINES: usize = 5;
/// Hugging Face repo of Phonon 31m, the Apache-2.0 English checkpoint.
pub const DEFAULT_REPO: &str = "gradium/phonon-31m-en";
/// Pinned so an upstream change can never alter (or break) what's cached.
pub const DEFAULT_REVISION: &str = "92741c5b07d085ff840e26fea8ce43110b87852f";

/// Contents of `config.toml`; every field is optional. Unknown keys are an
/// error so a typo (e.g. `sped = 1.2`) doesn't silently do nothing.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    pub quant: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub voice: Option<String>,
    pub speed: Option<f32>,
    pub lang: Option<String>,
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub builtin_rules: Option<bool>,
    pub normalize: Option<bool>,
    /// Show the progress bar and current line (when stderr is a terminal).
    pub progress: Option<bool>,
    /// Lines of the source shown under the progress bar, the current one in the middle.
    pub preview_lines: Option<usize>,
    /// Whole-word, case-insensitive respellings, e.g. `Logfire = "log fire"`.
    #[serde(default)]
    pub pronounce: BTreeMap<String, String>,
    /// Regex rewrite rules, applied in order before the built-in rules.
    #[serde(default)]
    pub rules: Vec<Rule>,
}

/// One regex rewrite rule (`fancy-regex` syntax, `$1`/`${name}` captures in
/// `replace`). Shared by user config and the built-in `rules.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub pattern: String,
    pub replace: String,
    /// Optional `[input, expected]` examples; checked in unit tests for the
    /// built-ins and at startup for user rules (a failure is a warning).
    #[serde(default)]
    pub tests: Vec<[String; 2]>,
}

/// Settings the CLI can override; also flattened into the clap parser.
#[derive(Debug, Default, Args)]
pub struct Overrides {
    /// Model weights: q8 (default, 65 MB), q4k (55 MB) or f32 (103 MB)
    #[arg(short, long)]
    pub quant: Option<String>,
    /// Local Phonon checkpoint directory to use instead of downloading one
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Voice, e.g. Freya (default), Hugh, Harper (see --list-voices)
    #[arg(short, long)]
    pub voice: Option<String>,
    /// Reading speed, 0.5 to 2.0; e.g. 1.2 is 20% faster
    #[arg(short, long)]
    pub speed: Option<f32>,
    /// Language of the text (en, fr, de, …), for normalisation; default from the voice
    #[arg(short, long)]
    pub lang: Option<String>,
    /// Lines of the source to show while reading, the current one in the middle [default: 5]
    #[arg(long)]
    pub preview_lines: Option<usize>,
}

/// Where the checkpoint comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelSource {
    /// Downloaded from `repo` at `revision`.
    Hub,
    /// A local checkpoint directory, used as-is.
    Dir(PathBuf),
}

/// Fully resolved settings, ready to use.
#[derive(Debug)]
pub struct Settings {
    pub model: ModelSource,
    pub quant: Quant,
    pub voice: String,
    pub speed: f32,
    pub lang: String,
    pub repo: String,
    pub revision: String,
    pub cache_dir: PathBuf,
    pub builtin_rules: bool,
    pub normalize: bool,
    pub progress: bool,
    pub preview_lines: usize,
    pub pronounce: BTreeMap<String, String>,
    pub rules: Vec<Rule>,
}

impl Settings {
    /// Merges CLI `overrides` over the config `file` over built-in defaults,
    /// validating values that would otherwise fail obscurely later.
    pub fn resolve(overrides: Overrides, file: FileConfig) -> Result<Self> {
        let model = match overrides.model_dir {
            Some(dir) => ModelSource::Dir(dir),
            None => file
                .model_dir
                .map_or(ModelSource::Hub, |dir| ModelSource::Dir(expand_tilde(&dir))),
        };
        let quant = match overrides
            .quant
            .or(file.quant)
            .as_deref()
            .unwrap_or(DEFAULT_QUANT)
        {
            "q8" => Quant::Q80,
            "q4k" => Quant::Q4k,
            "f32" => Quant::F32,
            other => bail!("quant must be q8, q4k or f32, got {other:?}"),
        };
        let voice = overrides
            .voice
            .or(file.voice)
            .unwrap_or_else(|| DEFAULT_VOICE.to_owned());
        let catalog_voice = phonon::find_voice(&voice);
        if catalog_voice.is_none() && voice != phonon::CHECKPOINT_VOICE {
            bail!("unknown voice {voice:?} (see --list-voices)");
        }
        let speed = overrides.speed.or(file.speed).unwrap_or(1.0);
        if !(0.5..=2.0).contains(&speed) {
            bail!("speed must be between 0.5 and 2.0, got {speed}");
        }
        let lang = overrides.lang.or(file.lang).unwrap_or_else(|| {
            catalog_voice
                .and_then(|v| v.language.clone())
                .unwrap_or_else(|| "en".to_owned())
        });
        let cache_dir = match file.cache_dir {
            Some(dir) => expand_tilde(&dir),
            None => dirs::cache_dir()
                .context("no cache directory on this platform")?
                .join("sayn"),
        };
        Ok(Self {
            model,
            quant,
            voice,
            speed,
            lang,
            repo: file.repo.unwrap_or_else(|| DEFAULT_REPO.to_owned()),
            revision: file.revision.unwrap_or_else(|| DEFAULT_REVISION.to_owned()),
            cache_dir,
            builtin_rules: file.builtin_rules.unwrap_or(true),
            normalize: file.normalize.unwrap_or(true),
            progress: file.progress.unwrap_or(true),
            preview_lines: overrides
                .preview_lines
                .or(file.preview_lines)
                .unwrap_or(DEFAULT_PREVIEW_LINES),
            pronounce: file.pronounce,
            rules: file.rules,
        })
    }
}

/// Loads the config file: `path` if given (it must exist), else the default
/// location if it exists, else an empty config.
pub fn load(path: Option<&Path>) -> Result<FileConfig> {
    let path = match path {
        Some(path) => path.to_owned(),
        None => match default_path() {
            Some(path) if path.exists() => path,
            _ => return Ok(FileConfig::default()),
        },
    };
    let contents =
        fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&contents).with_context(|| format!("parsing {}", path.display()))
}

/// `$XDG_CONFIG_HOME/sayn/config.toml`, falling back to `~/.config/…`
/// on every platform (macOS's `~/Library/Application Support` is awkward to edit).
pub fn default_path() -> Option<PathBuf> {
    let base = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".config")))?;
    Some(base.join("sayn").join("config.toml"))
}

/// Expands a leading `~/` (TOML has no shell to do it for us).
fn expand_tilde(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{FileConfig, ModelSource, Overrides, Settings};
    use ptts::synth::Quant;
    use std::path::PathBuf;

    fn file(toml: &str) -> FileConfig {
        toml::from_str(toml).unwrap()
    }

    /// Defaults apply when nothing is set; language follows the voice.
    #[test]
    fn defaults() {
        let s = Settings::resolve(Overrides::default(), FileConfig::default()).unwrap();
        assert_eq!((s.model, s.quant), (ModelSource::Hub, Quant::Q80));
        assert_eq!(
            (s.voice.as_str(), s.lang.as_str(), s.speed),
            ("Freya", "en", 1.0)
        );
        assert!(s.builtin_rules && s.normalize);
    }

    /// CLI beats config beats defaults, field by field.
    #[test]
    fn precedence() {
        let config = file("voice = \"Hugh\"\nspeed = 1.5\nquant = \"q4k\"");
        let cli = Overrides {
            speed: Some(0.8),
            voice: Some("Annika".into()),
            ..Overrides::default()
        };
        let s = Settings::resolve(cli, config).unwrap();
        assert_eq!(
            (s.voice.as_str(), s.lang.as_str(), s.speed),
            ("Annika", "de", 0.8)
        );
        assert_eq!(s.quant, Quant::Q4k);
    }

    /// A CLI `--model-dir` beats the config's.
    #[test]
    fn model_dir_precedence() {
        let s = Settings::resolve(Overrides::default(), file("model_dir = \"/x\"")).unwrap();
        assert_eq!(s.model, ModelSource::Dir(PathBuf::from("/x")));
        let cli = Overrides {
            model_dir: Some("/y".into()),
            ..Overrides::default()
        };
        let s = Settings::resolve(cli, file("model_dir = \"/x\"")).unwrap();
        assert_eq!(s.model, ModelSource::Dir(PathBuf::from("/y")));
    }

    /// Bad values fail at startup with a clear message.
    #[test]
    fn validation() {
        let bad_voice = Overrides {
            voice: Some("bf_emma".into()),
            ..Overrides::default()
        };
        assert!(Settings::resolve(bad_voice, FileConfig::default()).is_err());
        assert!(Settings::resolve(Overrides::default(), file("speed = 3.0")).is_err());
        assert!(Settings::resolve(Overrides::default(), file("quant = \"q5\"")).is_err());
        assert!(toml::from_str::<FileConfig>("sped = 1.2").is_err());
        // the pre-Phonon key is gone
        assert!(toml::from_str::<FileConfig>("model = \"model_quantized\"").is_err());
    }

    /// The documented config example parses.
    #[test]
    fn full_config_parses() {
        let config = file(
            "builtin_rules = false\n[pronounce]\nLogfire = \"log fire\"\n\
             [[rules]]\npattern = '\\bQ([1-4])\\b'\nreplace = 'quarter $1'\ntests = [['Q3', 'quarter 3']]",
        );
        assert_eq!(config.rules.len(), 1);
        assert_eq!(config.pronounce["Logfire"], "log fire");
    }
}
