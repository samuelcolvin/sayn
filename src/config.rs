//! Settings: built-in defaults, overridden by the TOML config file, overridden
//! by command-line flags. [`Settings::resolve`] is the single place that merges them.
use any_tts::models::kokoro::phonemizer::language_from_voice;
use anyhow::{Context, Result, bail};
use clap::Args;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Kokoro voice used when neither the config nor the CLI sets one: British female.
pub const DEFAULT_VOICE: &str = "bf_emma";
/// The int8 export: 92 MB, ~430 MB resident, ~0.4s of compute per second of speech.
pub const DEFAULT_MODEL: &str = "model_quantized";
/// Source lines shown under the progress bar while reading.
pub const DEFAULT_PREVIEW_LINES: usize = 5;
/// Hugging Face repo with Kokoro-82M v1.0 ONNX exports and voice packs.
pub const DEFAULT_REPO: &str = "onnx-community/Kokoro-82M-v1.0-ONNX";
/// Pinned so an upstream change can never alter (or break) what's cached.
pub const DEFAULT_REVISION: &str = "1939ad2a8e416c0acfeecc08a694d14ef25f2231";

/// Contents of `config.toml`; every field is optional. Unknown keys are an
/// error so a typo (e.g. `sped = 1.2`) doesn't silently do nothing.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    pub model: Option<String>,
    pub model_path: Option<PathBuf>,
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
    /// Kokoro ONNX variant: model, model_quantized, model_q8f16, model_fp16, model_uint8f16, …
    #[arg(short, long)]
    pub model: Option<String>,
    /// Local .onnx file to use instead of a downloaded variant (any Kokoro v1.0 export)
    #[arg(long, conflicts_with = "model")]
    pub model_path: Option<PathBuf>,
    /// Voice, e.g. bf_emma (default), bm_daniel, am_michael (see --list-voices)
    #[arg(short, long)]
    pub voice: Option<String>,
    /// Reading speed, 1.0 is normal; e.g. 1.2 is 20% faster
    #[arg(short, long)]
    pub speed: Option<f32>,
    /// Phonemizer language (en-gb, en-us, fr, es, …); default from the voice's first letter
    #[arg(short, long)]
    pub lang: Option<String>,
    /// Lines of the source to show while reading, the current one in the middle [default: 5]
    #[arg(long)]
    pub preview_lines: Option<usize>,
}

/// Which model file to synthesise with.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelSource {
    /// A variant name, downloaded from `onnx/<name>.onnx` in the repo.
    Variant(String),
    /// A local file, used as-is.
    Path(PathBuf),
}

/// Fully resolved settings, ready to use.
#[derive(Debug)]
pub struct Settings {
    pub model: ModelSource,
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
        // a CLI choice of either model kind beats both config keys
        let model = match (
            overrides.model_path,
            overrides.model,
            file.model_path,
            file.model,
        ) {
            (Some(path), _, _, _) => ModelSource::Path(path),
            (None, Some(name), _, _) => ModelSource::Variant(name),
            (None, None, Some(path), _) => ModelSource::Path(expand_tilde(&path)),
            (None, None, None, name) => {
                ModelSource::Variant(name.unwrap_or_else(|| DEFAULT_MODEL.to_owned()))
            }
        };
        if let ModelSource::Variant(name) = &model {
            check_name("model", name)?;
        }
        let voice = overrides
            .voice
            .or(file.voice)
            .unwrap_or_else(|| DEFAULT_VOICE.to_owned());
        check_name("voice", &voice)?;
        let speed = overrides.speed.or(file.speed).unwrap_or(1.0);
        if !(0.25..=4.0).contains(&speed) {
            bail!("speed must be between 0.25 and 4.0, got {speed}");
        }
        let lang = overrides
            .lang
            .or(file.lang)
            .unwrap_or_else(|| language_from_voice(&voice).to_owned());
        let cache_dir = match file.cache_dir {
            Some(dir) => expand_tilde(&dir),
            None => dirs::cache_dir()
                .context("no cache directory on this platform")?
                .join("sayn"),
        };
        Ok(Self {
            model,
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

/// Model and voice names become URL and file-name components, so restrict
/// them to the characters real names use rather than sanitising.
fn check_name(what: &str, name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !ok {
        bail!("invalid {what} name {name:?}: use letters, digits, '_' or '-'");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MODEL, FileConfig, ModelSource, Overrides, Settings};
    use std::path::PathBuf;

    fn file(toml: &str) -> FileConfig {
        toml::from_str(toml).unwrap()
    }

    /// Defaults apply when nothing is set; language follows the voice.
    #[test]
    fn defaults() {
        let s = Settings::resolve(Overrides::default(), FileConfig::default()).unwrap();
        assert_eq!(s.model, ModelSource::Variant(DEFAULT_MODEL.to_owned()));
        assert_eq!(
            (s.voice.as_str(), s.lang.as_str(), s.speed),
            ("bf_emma", "en-gb", 1.0)
        );
        assert!(s.builtin_rules && s.normalize);
    }

    /// CLI beats config beats defaults, field by field.
    #[test]
    fn precedence() {
        let config = file("voice = \"bf_emma\"\nspeed = 1.5\nmodel = \"model_q8f16\"");
        let cli = Overrides {
            speed: Some(0.8),
            voice: Some("am_adam".into()),
            ..Overrides::default()
        };
        let s = Settings::resolve(cli, config).unwrap();
        assert_eq!(
            (s.voice.as_str(), s.lang.as_str(), s.speed),
            ("am_adam", "en", 0.8)
        );
        assert_eq!(s.model, ModelSource::Variant("model_q8f16".into()));
    }

    /// A CLI `--model` beats a config `model_path`, and vice versa.
    #[test]
    fn model_source_precedence() {
        let cli = Overrides {
            model: Some("model".into()),
            ..Overrides::default()
        };
        let s = Settings::resolve(cli, file("model_path = \"/x.onnx\"")).unwrap();
        assert_eq!(s.model, ModelSource::Variant("model".into()));
        let cli = Overrides {
            model_path: Some("/y.onnx".into()),
            ..Overrides::default()
        };
        let s = Settings::resolve(cli, file("model = \"model_fp16\"")).unwrap();
        assert_eq!(s.model, ModelSource::Path(PathBuf::from("/y.onnx")));
    }

    /// Bad values fail at startup with a clear message.
    #[test]
    fn validation() {
        let bad_voice = Overrides {
            voice: Some("../etc".into()),
            ..Overrides::default()
        };
        assert!(Settings::resolve(bad_voice, FileConfig::default()).is_err());
        assert!(Settings::resolve(Overrides::default(), file("speed = 9.0")).is_err());
        assert!(toml::from_str::<FileConfig>("sped = 1.2").is_err());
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
