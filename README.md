# sayn

[![CI](https://github.com/samuelcolvin/sayn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/samuelcolvin/sayn/actions/workflows/ci.yml?query=branch%3Amain)
[![crates.io](https://img.shields.io/crates/v/sayn.svg)](https://crates.io/crates/sayn)
[![license](https://img.shields.io/github/license/samuelcolvin/sayn.svg)](https://github.com/samuelcolvin/sayn/blob/main/LICENSE)

`sayn` (pronounced "sane"), standing for "say nicely", reads text files aloud with
a local neural voice: a nicer macOS `say`.

It runs [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) on
ONNX Runtime, entirely offline after a one-off ~92 MB download, and starts
speaking about two seconds after launch while the rest of the text is
synthesised in the background. While it reads, a progress bar shows elapsed and
estimated time, above a few lines of the file itself (Markdown, code blocks and
all) with the line being read in the middle, brightening as it's spoken.

## Install

You need a recent Rust toolchain (edition 2024; install one with [rustup](https://rustup.rs)).
Then install from [crates.io](https://crates.io/crates/sayn):

```bash
cargo install sayn
```

This puts `sayn` in `~/.cargo/bin`, which rustup adds to your `PATH`. The build
also downloads a prebuilt ONNX Runtime library (via the `ort` crate), so it needs
network access. The voice model (~92 MB) downloads separately, the first time `sayn`
speaks. To upgrade to the latest release, run the same command again.

To install the development version from a checkout instead:

```bash
git clone https://github.com/samuelcolvin/sayn
cd sayn
make install  # cargo install --path . --locked
```

## Usage

```bash
sayn notes.md                       # Markdown is stripped (code blocks skipped)
sayn -v bm_daniel -s 1.2 report.txt # another voice, 20% faster
pbpaste | sayn                      # stdin
sayn -t "Hello there"               # literal text
sayn -o out.wav notes.md            # write a WAV instead of playing
sayn --print-text notes.md          # show what will be spoken, after rules
sayn --list-voices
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
   and a few respellings. English voices only.
4. **[text-processing-rs](https://github.com/FluidInference/text-processing-rs)**, a Rust port
   of NVIDIA NeMo's text normalisation grammars, for money (`$56m` → "fifty six million
   dollars"), units, dates, times, ordinals, fractions, Roman numerals, emails, phone numbers
   and abbreviations like `e.g.` and `Dr.`.

Use `--print-text` to see the result, and `--print-phonemes` to see how Kokoro will
pronounce each sentence when working out a respelling.

## Configuration

`~/.config/sayn/config.toml` (or `$XDG_CONFIG_HOME/sayn/config.toml`, or
`--config PATH`). Every key is optional and command-line flags win.

```toml
voice = "bf_emma"           # see --list-voices
speed = 1.0                 # 0.25 to 4.0
model = "model_quantized"   # ONNX variant: model (fp32, 325 MB), model_q8f16 (86 MB), …
# model_path = "~/models/kokoro.onnx"   # or any local Kokoro v1.0 ONNX export
# lang = "en-gb"            # default comes from the voice's first letter
# builtin_rules = false     # drop the built-in rules
# normalize = false         # skip text-processing-rs
# progress = false          # no progress bar or preview
# preview_lines = 5         # source lines shown while reading (0 = bar only)
# cache_dir = "~/Library/Caches/sayn"
# repo = "onnx-community/Kokoro-82M-v1.0-ONNX"
# revision = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"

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

The model and voices download on first use from
[onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)
on Hugging Face, pinned to one revision, into `~/Library/Caches/sayn/`. Every file's
SHA-256 is checked against [`src/checksums.txt`](src/checksums.txt), which is compiled
in. With a custom `repo` or `revision`, the hash Hugging Face reports for the file is
used instead.

## Development

```bash
make install-dev  # prek git hooks: rustfmt + clippy on every commit
make lint         # cargo fmt + clippy (pedantic)
make test
```

## License

MIT. The Kokoro model weights are Apache-2.0.

If `DEFAULT_REVISION` changes, regenerate `src/checksums.txt` from each file's LFS
`oid` in `https://huggingface.co/api/models/<repo>/tree/<revision>/<dir>?expand=true`
(the listing is paginated at 50 entries).
