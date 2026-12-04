# AGENTS.md

`sayn` (pronounced "sane") is a CLI that reads text aloud with local
Phonon TTS (Gradium's `ptts` crate). It started on Kokoro-82M, from nextcall's `src/kokoro.rs`.

## Layout

- `src/main.rs`: CLI (clap), reads inputs, runs synthesis on a worker thread feeding playback through a bounded channel
- `src/config.rs`: `FileConfig` (TOML) + `Overrides` (CLI) → `Settings::resolve`; precedence CLI > config > defaults
- `src/phonon.rs`: downloads (pinned HF revisions of the model and of `gradium/phonon-voices`, SHA-256s in `src/checksums.txt`, cached per repo/revision), the embedded voice catalog `src/voices.jsonl`, `Phonon` holds one primed `ptts` `Session` for many chunks
- `src/text.rs`: Markdown → paragraphs, `Rules` (user `[pronounce]`, user `[[rules]]`, then built-ins), `text-processing-rs` normalisation, sentence splitting, `Packer` (chunks of ~50 text tokens, sentences split over 200; first chunk is one sentence for fast start)
- `src/rules.toml`: built-in English rules; every rule needs `tests`, checked by `cargo test`
- `src/audio.rs`: rodio playback (each chunk wrapped in `Counted`, which counts samples played), WAV writing, and WSOLA `time_stretch` for `--speed` (Phonon has no speed control)
- `src/progress.rs`: `Track` (per chunk: sample count and the span of raw source it was spoken from, appended by the worker) and `Display` (indicatif bar + a preview of `preview_lines` wrapped lines of the *raw* source, current line in the middle, dim → normal as spoken; follows playback, not synthesis; hidden unless stderr is a TTY). Paragraphs carry source byte ranges (`text::Paragraph`) for this

## Checks

**Always run `make lint` and `make test`.** The prek pre-commit hook (`make install-dev`, config in `.pre-commit-config.yaml`) runs rustfmt and clippy too. Clippy runs with `pedantic` and `absolute_paths`.

## Docstrings and comments

Every struct, enum and function needs a concise docstring covering what it does,
why, and any foot-guns (trait impl methods excepted). Comments and field
docstrings should mostly be 1 line, at most 3; function docstrings ≤ 5 lines.
Keep docs up to date when changing code. Examples only on public items, ≤ 8
lines, and they must run in tests.

## Releasing

CI (`.github/workflows/ci.yml`) lints and tests every push and PR, and publishes
to crates.io with trusted publishing (OIDC, no token) when a tag is pushed:

1. Bump `version` in `Cargo.toml`, run `make lint` (updates `Cargo.lock`), commit and push
2. Create a GitHub release with tag `vX.Y.Z` matching that version (or `git tag vX.Y.Z && git push --tags`)
3. The `release` job checks the tag matches `Cargo.toml`, then runs `cargo publish`
