# sayn

[![CI](https://github.com/samuelcolvin/sayn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/samuelcolvin/sayn/actions/workflows/ci.yml?query=branch%3Amain)
[![crates.io](https://img.shields.io/crates/v/sayn.svg)](https://crates.io/crates/sayn)
[![license](https://img.shields.io/github/license/samuelcolvin/sayn.svg)](https://github.com/samuelcolvin/sayn/blob/main/LICENSE)

`sayn` (pronounced "sane"), standing for "say nicely", reads text files aloud with
a local neural voice: a nicer macOS `say`.

It runs Gradium's [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en) (Apache-2.0)
on [`ptts`](https://crates.io/crates/ptts), Gradium's pure-Rust runtime, entirely offline
after a one-off ~65 MB download. It starts speaking 0.1–0.6s after launch (depending on
the length of the first sentence) while the rest of the text is synthesised in the
background, at well over ten times real time on a laptop CPU. While it reads, a progress
bar shows elapsed and estimated time, above a few lines of the file itself (Markdown,
code blocks and all) with the line being read in the middle, brightening as it's spoken.

Phonon 31m speaks English, in any of 37 voices: British, American and a few characters
(`sayn --list-voices`). The default is Freya, a young British voice.

## Install

You need a recent Rust toolchain (edition 2024; install one with [rustup](https://rustup.rs)).
Then install from [crates.io](https://crates.io/crates/sayn):

```bash
cargo install sayn
```

This puts `sayn` in `~/.cargo/bin`, which rustup adds to your `PATH`. The model
(~65 MB) and voice (~0.3 MB) download the first time `sayn` speaks. To upgrade to the
latest release, run the same command again.

To install the development version from a checkout instead:

```bash
git clone https://github.com/samuelcolvin/sayn
cd sayn
make install  # cargo install --path . --locked
```

## Usage

```bash
sayn notes.md                       # Markdown is stripped (code blocks skipped)
sayn -v Hugh -s 1.2 report.txt      # another voice, 20% faster
pbpaste | sayn                      # stdin
sayn -t "Hello there"               # literal text
sayn -o out.wav notes.md            # write a WAV instead of playing
sayn --print-text notes.md          # show what will be spoken, after rules
sayn --list-voices                  # voices with descriptions
sayn --preview-lines 9 notes.md     # show more of the source while reading
sayn --no-progress notes.md         # no progress bar or preview
```

## Text normalisation

Before synthesis, text goes through, in order:

1. **Markdown stripping** for `.md` files (or `--markdown`): headings, paragraphs and list
   items each get a pause; code blocks, images and HTML are skipped.
2. **Your rules** from the config file (`[pronounce]`, then `[[rules]]`).
3. **Built-in rules** ([`src/rules.toml`](src/rules.toml)): URLs read as their host,
   `£3.5bn`, `3x`, `~5%`, `v2.11.3`, ranges like `10-20`, `€20/month`, `w/`, `1:1`, arrows,
   and a few respellings. English only.
4. **[text-processing-rs](https://github.com/FluidInference/text-processing-rs)**, a Rust port
   of NVIDIA NeMo's text normalisation grammars, for money (`$56m` → "fifty six million
   dollars"), units, dates, times, ordinals, fractions, Roman numerals, emails, phone numbers
   and abbreviations like `e.g.` and `Dr.`.
5. **ptts's own normalisation**, which folds characters the model never saw (typographic
   quotes, emoji), turns `;` and brackets into commas and spells out symbols.

Use `--print-text` to see the result. `--speed` is applied afterwards by time-stretching
the audio (pitch is kept), since Phonon has no speed control of its own.

## Configuration

`~/.config/sayn/config.toml` (or `$XDG_CONFIG_HOME/sayn/config.toml`, or
`--config PATH`). Every key is optional and command-line flags win.

```toml
voice = "Freya"             # see --list-voices
speed = 1.0                 # 0.5 to 2.0
quant = "q8"                # weights: q8 (65 MB), q4k (55 MB) or f32 (103 MB)
# model_dir = "~/models/phonon-40m-fr"  # a local Phonon checkpoint instead
# lang = "en"               # default comes from the voice
# builtin_rules = false     # drop the built-in rules
# normalize = false         # skip text-processing-rs
# progress = false          # no progress bar or preview
# preview_lines = 5         # source lines shown while reading (0 = bar only)
# cache_dir = "~/Library/Caches/sayn"
# repo = "gradium/phonon-31m-en"
# revision = "92741c5b07d085ff840e26fea8ce43110b87852f"

# whole-word, case-insensitive respellings
[pronounce]
Kubernetes = "koo ber net ees"
nginx = "engine x"

# regex rules (fancy-regex syntax, so lookarounds work; $1 for captures),
# applied in order before the built-in rules. `tests` are optional
# [input, expected output] pairs, checked at startup with a warning on mismatch.
[[rules]]
pattern = '\bQ([1-4])\b'
replace = 'quarter $1'
tests = [["Q3 results", "quarter 3 results"]]
```

## Downloads

The model downloads on first use from
[gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) and the voice
from [gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices) on Hugging
Face, each pinned to one revision, into `~/Library/Caches/sayn/`. Every file's SHA-256
is checked against [`src/checksums.txt`](src/checksums.txt), which is compiled in. With
a custom `repo` or `revision`, the hash Hugging Face reports for the file is used
instead (LFS files only).

The Phonon 40m models (French, German, Spanish, Portuguese, multilingual) are CC BY-NC
and gated on Hugging Face, so `sayn` doesn't download them. Download one yourself and
point `model_dir` at it, then pick a voice in its language.

## Development

```bash
make install-dev  # prek git hooks: rustfmt + clippy on every commit
make lint         # cargo fmt + clippy (pedantic)
make test
```

## License

MIT. The Phonon 31m weights are Apache-2.0; voices have
[their own terms](https://huggingface.co/gradium/phonon-voices).

If `DEFAULT_REVISION` or `VOICES_REVISION` changes, regenerate `src/checksums.txt`
from each file's LFS `oid` in
`https://huggingface.co/api/models/<repo>/tree/<revision>/<dir>?expand=true` (the
listing is paginated at 50 entries), hashing `config.json` and `tokenizer.json`
yourself, and replace `src/voices.jsonl` with the catalog at the new voices revision.
