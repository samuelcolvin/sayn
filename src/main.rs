//! `sayn` (pronounced "sane"): read text files (or stdin) aloud with local Phonon TTS — a
//! nicer macOS `say`. Text goes through Markdown stripping, rewrite rules and
//! number/money/date normalisation (see `text`), then is synthesised chunk by
//! chunk on a worker thread while earlier chunks play.
mod audio;
mod config;
mod phonon;
mod progress;
mod text;

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use std::fs;
use std::io::{self, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::{Arc, mpsc};
use std::thread;

use config::{Overrides, Settings};

/// Pause after each paragraph, heading and list item.
const PARAGRAPH_PAUSE_MS: u32 = 350;

/// Read text aloud with local Phonon TTS: a nicer `say`.
///
/// Settings come from ~/.config/sayn/config.toml (see --config), overridden by flags.
#[derive(Parser)]
#[command(version)]
#[expect(clippy::struct_excessive_bools, reason = "independent CLI flags")]
struct Cli {
    /// Files to read ("-" for stdin). Reads stdin if none are given.
    files: Vec<PathBuf>,
    /// Speak this text instead of reading files
    #[arg(short, long, conflicts_with = "files")]
    text: Option<String>,
    #[command(flatten)]
    overrides: Overrides,
    /// Write a WAV file instead of playing
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Treat input as Markdown (default for .md/.markdown files)
    #[arg(long, conflicts_with = "plain")]
    markdown: bool,
    /// Treat input as plain text, even .md files
    #[arg(long)]
    plain: bool,
    /// Config file [default: $XDG_CONFIG_HOME or ~/.config/sayn/config.toml]
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// List the available voices and exit
    #[arg(long)]
    list_voices: bool,
    /// Print the text as the model will read it (after rules and normalisation) and exit
    #[arg(long)]
    print_text: bool,
    /// Don't show the progress bar and current line
    #[arg(long)]
    no_progress: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.list_voices {
        list_voices();
        return Ok(());
    }

    let settings = Settings::resolve(cli.overrides, config::load(cli.config.as_deref())?)?;
    let rules = text::Rules::new(&settings)?;
    for warning in rules.check_user_tests(&settings.rules) {
        eprintln!("warning: {warning}");
    }

    let (source, raw_paragraphs) = read_inputs(cli.text, &cli.files, cli.markdown, cli.plain)?;
    // (spoken text, source range) per paragraph with anything left to say
    let prepared: Vec<(String, Range<usize>)> = raw_paragraphs
        .into_iter()
        .map(|p| (prepare(&p.text, &rules, &settings), p.source))
        .filter(|(text, _)| !text.is_empty())
        .collect();
    let paragraphs: Vec<String> = prepared.iter().map(|(text, _)| text.clone()).collect();
    if cli.print_text {
        let normalization = phonon::normalization(&settings.lang);
        for (i, paragraph) in paragraphs.iter().enumerate() {
            let sep = if i == 0 { "" } else { "\n" };
            println!("{sep}{}", normalization.apply(paragraph));
        }
        return Ok(());
    }
    if paragraphs.is_empty() {
        eprintln!("nothing to say");
        return Ok(());
    }

    let files = phonon::ensure_files(&settings)?;
    let track = Arc::new(progress::Track::new(
        prepared
            .iter()
            .map(|(text, range)| (text.as_str(), range.clone())),
    ));
    let mode = if cli.output.is_some() {
        progress::Mode::Synthesis
    } else {
        progress::Mode::Playback
    };
    let display = progress::Display::new(
        Arc::clone(&track),
        source,
        mode,
        settings.progress && !cli.no_progress,
        settings.preview_lines,
    );
    // Ctrl-C would otherwise leave a half-drawn bar behind
    let bar = display.bar();
    ctrlc::set_handler(move || {
        bar.finish_and_clear();
        process::exit(130);
    })?;

    // bounded: synthesis runs at most two chunks ahead of playback
    let (tx, rx) = mpsc::sync_channel(2);
    let worker_track = Arc::clone(&track);
    let (quant, lang, speed) = (settings.quant, settings.lang.clone(), settings.speed);
    let worker = thread::spawn(move || {
        let result = phonon::Phonon::load(&files, quant, &lang, speed)
            .and_then(|model| synthesize_all(&model, &paragraphs, &worker_track, &tx));
        if let Err(err) = result {
            let _ = tx.send(Err(err));
        }
    });
    let result = match &cli.output {
        Some(path) => audio::write_wav(path, &rx, || display.update()),
        None => audio::play(&rx, &track.played_counter(), || display.update()),
    };
    display.finish();
    result?;
    worker
        .join()
        .map_err(|_| anyhow!("synthesis thread panicked"))?;
    Ok(())
}

/// Sends each chunk's samples to `tx` in order, with a pause appended after
/// paragraphs, recording each in `track` for the progress display. Errors
/// with "playback stopped" if the receiver hangs up.
fn synthesize_all(
    model: &phonon::Phonon,
    paragraphs: &[String],
    track: &progress::Track,
    tx: &mpsc::SyncSender<Result<Vec<f32>>>,
) -> Result<()> {
    text::for_each_chunk(
        paragraphs,
        |s| model.count_tokens(s),
        phonon::TARGET_TOKENS,
        phonon::MAX_TOKENS,
        |paragraph, chunk| {
            let mut samples = model.synthesize(&chunk.text)?;
            if chunk.pause_after {
                samples.extend(audio::silence(PARAGRAPH_PAUSE_MS));
            }
            track.add_chunk(paragraph, &chunk.text, chunk.pause_after, samples.len());
            tx.send(Ok(samples))
                .map_err(|_| anyhow!("playback stopped"))
        },
    )
}

/// Prints the catalog's voices grouped by locale, English first, with descriptions.
fn list_voices() {
    println!(
        "Phonon 31m (the default model) speaks English; other languages need a Phonon 40m model.\n"
    );
    let mut locales: Vec<&str> = phonon::VOICES
        .iter()
        .map(|v| v.locale.as_deref().unwrap_or("other"))
        .collect();
    locales.sort_by_key(|l| (!l.starts_with("en"), *l));
    locales.dedup();
    for locale in locales {
        println!("{locale}:");
        for voice in phonon::VOICES
            .iter()
            .filter(|v| v.locale.as_deref().unwrap_or("other") == locale)
        {
            let gender = voice.gender.as_deref().unwrap_or("");
            let description = voice.description.as_deref().unwrap_or("");
            println!("  {:<26} {gender:<7} {description}", voice.name);
        }
    }
    println!("\ndefault: the checkpoint's own voice");
}

/// Applies rewrite rules then (unless disabled) number/money/date normalisation.
fn prepare(paragraph: &str, rules: &text::Rules, settings: &Settings) -> String {
    let rewritten = rules.apply(paragraph);
    if settings.normalize {
        text::normalize(&rewritten, &settings.lang)
    } else {
        rewritten
    }
}

/// Reads `--text`, the given files, or stdin, and splits each into paragraphs
/// (as Markdown for `.md`/`.markdown` files or `--markdown`, unless `--plain`).
/// Returns the raw inputs joined by blank lines (shown in the preview) and the
/// paragraphs, whose source ranges index into it.
fn read_inputs(
    text: Option<String>,
    files: &[PathBuf],
    markdown: bool,
    plain: bool,
) -> Result<(String, Vec<text::Paragraph>)> {
    let split = |contents: &str, is_markdown: bool| {
        if is_markdown && !plain {
            text::markdown_paragraphs(contents)
        } else {
            text::plain_paragraphs(contents)
        }
    };
    if let Some(text) = text {
        let paragraphs = split(&text, markdown);
        return Ok((text, paragraphs));
    }
    let stdin = [PathBuf::from("-")];
    let files = if files.is_empty() { &stdin[..] } else { files };
    let mut source = String::new();
    let mut paragraphs = Vec::new();
    for file in files {
        let contents = if file == Path::new("-") {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("reading stdin")?;
            buf
        } else {
            fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?
        };
        let is_markdown = markdown
            || file
                .extension()
                .is_some_and(|ext| ext == "md" || ext == "markdown");
        if !source.is_empty() {
            source.push_str("\n\n");
        }
        let offset = source.len();
        paragraphs.extend(split(&contents, is_markdown).into_iter().map(|mut p| {
            p.source = p.source.start + offset..p.source.end + offset;
            p
        }));
        source.push_str(&contents);
    }
    Ok((source, paragraphs))
}
