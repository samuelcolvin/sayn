//! Turning input text into speakable chunks: Markdown stripping, rewrite rules
//! (user, then built-in), `text-processing-rs` normalisation ("$56m" -> "fifty
//! six million dollars"), sentence splitting, and packing sentences into
//! chunks of about the size Phonon generates in one go.
use anyhow::{Context, Result};
use fancy_regex::{Captures, Regex};
use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use std::collections::BTreeMap;
use std::mem;
use std::ops::Range;
use std::sync::LazyLock;

use crate::config::{FileConfig, Rule, Settings};

/// Built-in English rules, parsed from the embedded `rules.toml`.
static BUILTIN_RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    toml::from_str::<FileConfig>(include_str!("rules.toml"))
        .expect("embedded rules.toml is valid")
        .rules
});

/// A speakable paragraph and the byte range of the source it came from, so
/// the preview can show (and highlight) the raw text being read.
#[derive(Debug, Clone, PartialEq)]
pub struct Paragraph {
    pub text: String,
    pub source: Range<usize>,
}

/// Splits Markdown into speakable paragraphs: prose, list items, table cells
/// and link text are kept; code blocks, HTML and images are dropped; inline
/// code keeps its text. Headings and list items become their own paragraphs,
/// so each is followed by a pause.
pub fn markdown_paragraphs(markdown: &str) -> Vec<Paragraph> {
    let mut paragraphs = Vec::new();
    let mut current = String::new();
    // source span of the text in `current`, from its first to last text event
    let mut span: Option<Range<usize>> = None;
    // nesting depth of elements whose text is skipped (code blocks, images)
    let mut skip = 0usize;
    let flush =
        |current: &mut String, span: &mut Option<Range<usize>>, paragraphs: &mut Vec<Paragraph>| {
            let text = current.split_whitespace().collect::<Vec<_>>().join(" ");
            // a table row ends with the last cell's ", " separator
            let text = text.trim_end_matches([',', ' ']);
            if let Some(source) = span.take()
                && !text.is_empty()
            {
                paragraphs.push(Paragraph {
                    text: text.to_owned(),
                    source,
                });
            }
            current.clear();
        };
    let parser = Parser::new_ext(markdown, pulldown_cmark::Options::ENABLE_TABLES);
    for (event, range) in parser.into_offset_iter() {
        match event {
            Event::Start(Tag::CodeBlock(_) | Tag::Image { .. } | Tag::HtmlBlock) => skip += 1,
            Event::End(TagEnd::CodeBlock | TagEnd::Image | TagEnd::HtmlBlock) => {
                skip = skip.saturating_sub(1);
            }
            _ if skip > 0 => {}
            Event::Text(text) | Event::Code(text) => {
                current.push_str(&text);
                span = Some(span.map_or(range.clone(), |s| s.start..range.end));
            }
            Event::SoftBreak | Event::HardBreak => current.push(' '),
            Event::End(TagEnd::TableCell) => current.push_str(", "),
            // a list item's nested paragraph shouldn't split it from its marker text
            Event::Start(Tag::Item | Tag::Heading { .. })
            | Event::End(
                TagEnd::Paragraph
                | TagEnd::Heading(_)
                | TagEnd::Item
                | TagEnd::TableHead
                | TagEnd::TableRow,
            ) => flush(&mut current, &mut span, &mut paragraphs),
            _ => {}
        }
    }
    flush(&mut current, &mut span, &mut paragraphs);
    paragraphs
}

/// Splits plain text into paragraphs at blank lines; single newlines within
/// a paragraph are hard wraps, so they're joined with spaces.
pub fn plain_paragraphs(text: &str) -> Vec<Paragraph> {
    let mut paragraphs = Vec::new();
    let mut offset = 0;
    for piece in text.split("\n\n") {
        let words = piece.split_whitespace().collect::<Vec<_>>().join(" ");
        if !words.is_empty() {
            // the piece minus surrounding whitespace, as a range of `text`
            let start = offset + (piece.len() - piece.trim_start().len());
            let end = offset + piece.trim_end().len();
            paragraphs.push(Paragraph {
                text: words,
                source: start..end,
            });
        }
        offset += piece.len() + 2;
    }
    paragraphs
}

/// A compiled rewrite rule; `source` is the pattern, for error messages.
struct CompiledRule {
    regex: Regex,
    replace: String,
    source: String,
}

/// The ordered rewrite rules: user `[pronounce]`, then user `[[rules]]`, then
/// (for English, unless disabled) the built-ins — so users can pre-empt any
/// built-in. Rules see the output of the rules before them.
pub struct Rules(Vec<CompiledRule>);

impl Rules {
    /// Compiles the rules for `settings`; an invalid user regex is an error
    /// naming the pattern.
    pub fn new(settings: &Settings) -> Result<Self> {
        let builtins = settings.builtin_rules && settings.lang.starts_with("en");
        Self::compile(&settings.pronounce, &settings.rules, builtins)
    }

    fn compile(
        pronounce: &BTreeMap<String, String>,
        rules: &[Rule],
        builtins: bool,
    ) -> Result<Self> {
        let respellings = pronounce.iter().map(|(word, say)| Rule {
            // lookarounds rather than \b, which never matches next to "+" (C++)
            pattern: format!(r"(?i)(?<!\w){}(?!\w)", fancy_regex::escape(word)),
            // `$` would be read as a capture reference
            replace: say.replace('$', "$$"),
            tests: Vec::new(),
        });
        let builtin = builtins
            .then_some(BUILTIN_RULES.iter())
            .into_iter()
            .flatten();
        let compiled = respellings
            .chain(rules.iter().cloned())
            .chain(builtin.cloned())
            .map(|rule| {
                let regex = Regex::new(&rule.pattern)
                    .with_context(|| format!("invalid rule pattern {:?}", rule.pattern))?;
                Ok(CompiledRule {
                    regex,
                    replace: rule.replace,
                    source: rule.pattern,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self(compiled))
    }

    /// Applies every rule in order. A rule that hits fancy-regex's
    /// backtracking limit is skipped (with a warning) rather than aborting.
    pub fn apply(&self, text: &str) -> String {
        let mut text = text.to_owned();
        for rule in &self.0 {
            match rule.regex.try_replacen(&text, 0, rule.replace.as_str()) {
                Ok(replaced) => text = replaced.into_owned(),
                Err(err) => eprintln!("warning: rule {:?} failed: {err}", rule.source),
            }
        }
        text
    }

    /// Checks the `tests` examples of the user's `rules` against the full
    /// rule set, returning a message per mismatch (shown as warnings).
    pub fn check_user_tests(&self, rules: &[Rule]) -> Vec<String> {
        rules
            .iter()
            .flat_map(|rule| rule.tests.iter().map(move |test| (rule, test)))
            .filter_map(|(rule, [input, expected])| {
                let got = self.apply(input);
                (got != *expected).then(|| {
                    format!(
                        "rule {:?}: {input:?} became {got:?}, expected {expected:?}",
                        rule.pattern
                    )
                })
            })
            .collect()
    }
}

/// Normalises numbers, money, units, dates etc. to words with
/// `text-processing-rs` (NeMo's grammars). Only for the languages it
/// supports; others pass through to ptts's own normalisation.
pub fn normalize(text: &str, lang: &str) -> String {
    let tn_lang = match lang.split('-').next().unwrap_or(lang) {
        tn @ ("en" | "fr" | "es" | "de" | "zh" | "hi" | "ja") => tn,
        "cmn" => "zh",
        _ => return text.to_owned(),
    };
    let normalized = text_processing_rs::tn_normalize_sentence_lang(text, tn_lang);
    spell_digits(&normalized, tn_lang)
}

/// Numbers left after normalisation (glued to letters or punctuation, e.g.
/// "H100", "Qwen3.5", "2,000-token") would be read digit by digit or not at
/// all, so each is normalised on its own and spliced back in, spaced from
/// adjacent letters.
fn spell_digits(text: &str, tn_lang: &str) -> String {
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\d+(?:[.,]\d+)*").expect("valid regex"));
    NUMBER
        .replace_all(text, |caps: &Captures| {
            let m = caps.get(0).expect("whole match");
            let words = text_processing_rs::tn_normalize_sentence_lang(m.as_str(), tn_lang);
            let before = text[..m.start()]
                .chars()
                .next_back()
                .is_some_and(char::is_alphabetic);
            let after = text[m.end()..]
                .chars()
                .next()
                .is_some_and(char::is_alphabetic);
            format!(
                "{}{words}{}",
                if before { " " } else { "" },
                if after { " " } else { "" }
            )
        })
        .into_owned()
}

/// Splits a paragraph into sentences after `.`, `!`, `?` or `;` (plus any
/// closing quotes/brackets) followed by whitespace. Punctuation stays with
/// its sentence so the model intones it.
pub fn sentences(paragraph: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = paragraph.char_indices().peekable();
    while let Some((_, c)) = chars.next() {
        if !matches!(c, '.' | '!' | '?' | ';' | '…') {
            continue;
        }
        while let Some(&(_, next)) = chars.peek() {
            if matches!(next, '"' | '\'' | '”' | '’' | ')' | ']' | '.' | '!' | '?') {
                chars.next();
            } else {
                break;
            }
        }
        if let Some(&(i, next)) = chars.peek()
            && next.is_whitespace()
        {
            out.push(paragraph[start..i].trim());
            start = i;
        }
    }
    out.push(paragraph[start..].trim());
    out.retain(|s| !s.is_empty());
    out
}

/// A unit of synthesis: one or more whole sentences, or part of a long one.
#[derive(Debug, PartialEq)]
pub struct Chunk {
    /// Approximate text token count, for packing.
    pub tokens: usize,
    /// The text spoken, for `--verbose`-style debugging and tests.
    pub text: String,
    /// Ends a paragraph, so a pause should follow.
    pub pause_after: bool,
}

/// Packs sentences into chunks of up to `target` tokens (a longer sentence is
/// a chunk on its own). The first chunk is a single sentence so audio starts
/// quickly. Short chunks keep the progress display close to the speech.
pub struct Packer {
    target: usize,
    tokens: usize,
    text: String,
    emitted_any: bool,
}

impl Packer {
    pub fn new(target: usize) -> Self {
        Self {
            target,
            tokens: 0,
            text: String::new(),
            emitted_any: false,
        }
    }

    /// Adds a sentence of `tokens` tokens, returning any chunks completed.
    pub fn push(&mut self, tokens: usize, text: &str) -> Vec<Chunk> {
        let mut done = Vec::new();
        if !self.text.is_empty() && self.tokens + tokens > self.target {
            done.extend(self.take(false));
        }
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.tokens += tokens;
        self.text.push_str(text);
        if !self.emitted_any {
            done.extend(self.take(false));
        }
        done
    }

    /// Ends a paragraph: flushes the pending chunk, marked to pause after.
    /// If nothing is pending, the previous chunk already ended the paragraph's
    /// audio and the caller marks the pause itself (see [`for_each_chunk`]).
    pub fn end_paragraph(&mut self) -> Option<Chunk> {
        self.take(true)
    }

    fn take(&mut self, pause_after: bool) -> Option<Chunk> {
        if self.text.is_empty() {
            return None;
        }
        self.emitted_any = true;
        Some(Chunk {
            tokens: mem::take(&mut self.tokens),
            text: mem::take(&mut self.text),
            pause_after,
        })
    }
}

/// Splits `text` into pieces of at most `max` tokens (with their counts): at
/// commas first, then between words; a single word over the limit is left
/// whole for ptts to cut.
fn split_long(
    text: &str,
    count: &impl Fn(&str) -> Result<usize>,
    max: usize,
) -> Result<Vec<(usize, String)>> {
    let tokens = count(text)?;
    if tokens <= max {
        return Ok(vec![(tokens, text.to_owned())]);
    }
    let parts: Vec<&str> = if text.contains(", ") {
        text.split_inclusive(", ").collect()
    } else {
        text.split_inclusive(' ').collect()
    };
    if parts.len() < 2 {
        return Ok(vec![(tokens, text.to_owned())]);
    }
    let mut out = Vec::new();
    let mut buf = String::new();
    for part in parts {
        let candidate = format!("{buf}{part}");
        if !buf.is_empty() && count(candidate.trim())? > max {
            out.extend(split_long(buf.trim(), count, max)?);
            part.clone_into(&mut buf);
        } else {
            buf = candidate;
        }
    }
    if !buf.trim().is_empty() {
        out.extend(split_long(buf.trim(), count, max)?);
    }
    Ok(out)
}

/// Drives chunking over prepared paragraphs, calling `emit` with each chunk
/// and the index of its paragraph (chunks never span paragraphs), in order.
/// `count` gives a text's token count (injected so tests don't need the
/// model); chunks aim for `target` tokens and sentences over `max` are split.
/// Sentences with nothing speakable are skipped.
pub fn for_each_chunk(
    paragraphs: &[String],
    count: impl Fn(&str) -> Result<usize>,
    target: usize,
    max: usize,
    mut emit: impl FnMut(usize, Chunk) -> Result<()>,
) -> Result<()> {
    let mut packer = Packer::new(target);
    for (index, paragraph) in paragraphs.iter().enumerate() {
        let mut emit = |chunk| emit(index, chunk);
        // the most recent chunk of this paragraph, held back so the paragraph's
        // last chunk can be marked with a pause
        let mut held: Option<Chunk> = None;
        for sentence in sentences(paragraph) {
            if !sentence.chars().any(char::is_alphanumeric) {
                continue;
            }
            for (tokens, text) in split_long(sentence, &count, max)? {
                for chunk in packer.push(tokens, &text) {
                    if let Some(prev) = held.replace(chunk) {
                        emit(prev)?;
                    }
                }
            }
        }
        match (packer.end_paragraph(), held) {
            (Some(last), prev) => {
                if let Some(prev) = prev {
                    emit(prev)?;
                }
                emit(last)?;
            }
            (None, Some(mut last)) => {
                last.pause_after = true;
                emit(last)?;
            }
            (None, None) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        BUILTIN_RULES, Chunk, Rules, for_each_chunk, markdown_paragraphs, normalize,
        plain_paragraphs, sentences,
    };
    use crate::config::Rule;
    use anyhow::Result;
    use std::collections::BTreeMap;

    /// Fake token count: one token per word, so tests can reason about sizes.
    #[expect(clippy::unnecessary_wraps, reason = "matches the counter signature")]
    fn words(text: &str) -> Result<usize> {
        Ok(text.split_whitespace().count())
    }

    fn chunks(paragraphs: &[&str], target: usize, max: usize) -> Vec<Chunk> {
        let paragraphs: Vec<String> = paragraphs.iter().map(|p| (*p).to_owned()).collect();
        let mut out = Vec::new();
        for_each_chunk(&paragraphs, words, target, max, |_, c| {
            out.push(c);
            Ok(())
        })
        .unwrap();
        out
    }

    fn builtins() -> Rules {
        Rules::compile(&BTreeMap::new(), &[], true).unwrap()
    }

    /// Every built-in rule's examples hold against the full built-in set.
    #[test]
    fn builtin_rule_examples() {
        let rules = builtins();
        let mut checked = 0;
        for rule in BUILTIN_RULES.iter() {
            for [input, expected] in &rule.tests {
                assert_eq!(&rules.apply(input), expected, "rule {:?}", rule.pattern);
                checked += 1;
            }
            assert!(
                !rule.tests.is_empty(),
                "rule {:?} has no tests",
                rule.pattern
            );
        }
        assert!(checked > 15);
    }

    /// Rules then normalisation, end to end.
    #[test]
    fn rules_and_normalisation() {
        let rules = builtins();
        let cases = [
            ("We raised $56m.", "We raised fifty six million dollars."),
            (
                "Revenue was £3.5bn, up 12%.",
                "Revenue was three point five billion pounds, up twelve percent.",
            ),
            ("e.g. 3km", "for example three kilometers"),
            ("Pages 10-20", "Pages ten to twenty"),
            ("It is 3x faster", "It is three times faster"),
            // digits the normaliser leaves are spelt out by `spell_digits`
            ("a 2,000-token prompt", "a two thousand-token prompt"),
            (
                "Qwen3.5 on an H100:8",
                "Qwen three point five on an H one hundred:eight",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(normalize(&rules.apply(input), "en-gb"), expected, "{input}");
        }
        // languages text-processing-rs doesn't cover pass through
        assert_eq!(normalize("3 mele", "it"), "3 mele");
    }

    /// User respellings are whole-word, case-insensitive, regex-escaped, and
    /// run before the built-ins (so they can override them).
    #[test]
    fn user_rules_first() {
        let pronounce = BTreeMap::from([
            ("C++".to_owned(), "see plus plus".to_owned()),
            ("Pydantic".to_owned(), "py dantic".to_owned()),
        ]);
        let rules = Rules::compile(&pronounce, &[], true).unwrap();
        assert_eq!(
            rules.apply("c++ and PYDANTIC, Pydantics"),
            "see plus plus and py dantic, Pydantics"
        );
        let user = [Rule {
            pattern: r"\bQ([1-4])\b".into(),
            replace: "quarter $1".into(),
            tests: vec![["Q3".into(), "quarter 3".into()]],
        }];
        let rules = Rules::compile(&BTreeMap::new(), &user, true).unwrap();
        assert_eq!(rules.check_user_tests(&user), Vec::<String>::new());
        let wrong = [Rule {
            tests: vec![["Q3".into(), "Q three".into()]],
            ..user[0].clone()
        }];
        assert_eq!(rules.check_user_tests(&wrong).len(), 1);
    }

    /// An invalid user regex is an error naming the pattern.
    #[test]
    fn invalid_rule() {
        let user = [Rule {
            pattern: "(unclosed".into(),
            replace: String::new(),
            tests: Vec::new(),
        }];
        let err = Rules::compile(&BTreeMap::new(), &user, false)
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("(unclosed"), "{err:#}");
    }

    /// Markdown: code dropped, link text kept, headings/items are paragraphs.
    #[test]
    fn markdown() {
        let md = "# Title\n\nSome *bold* text with [a link](https://x.com) and `code`.\n\n\
                  ```rust\nfn main() {}\n```\n\n- one\n- two\n\n![alt](img.png) <b>hi</b>\n\n| a | b |\n|---|---|\n| 1 | 2 |\n";
        let paragraphs = markdown_paragraphs(md);
        let texts: Vec<&str> = paragraphs.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "Title",
                "Some bold text with a link and code.",
                "one",
                "two",
                "hi",
                "a, b",
                "1, 2"
            ]
        );
        // source ranges cover the text, not the markup around it
        assert_eq!(&md[paragraphs[0].source.clone()], "Title");
        assert_eq!(
            &md[paragraphs[1].source.clone()],
            "Some *bold* text with [a link](https://x.com) and `code`."
        );
    }

    /// Plain text: blank lines split paragraphs, hard wraps are joined.
    #[test]
    fn plain() {
        let text = "one\ntwo\n\n\nthree  \n";
        let paragraphs = plain_paragraphs(text);
        let texts: Vec<&str> = paragraphs.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(texts, ["one two", "three"]);
        let sources: Vec<&str> = paragraphs.iter().map(|p| &text[p.source.clone()]).collect();
        assert_eq!(sources, ["one\ntwo", "three"]);
    }

    /// Sentence boundaries, keeping punctuation and closing quotes.
    #[test]
    fn sentence_split() {
        assert_eq!(
            sentences(r#"Hi there. "Really?" she said; yes! v2.5 is out… ok"#),
            [
                "Hi there.",
                r#""Really?""#,
                "she said;",
                "yes!",
                "v2.5 is out…",
                "ok"
            ]
        );
    }

    /// First chunk is one sentence; later sentences pack up to the target;
    /// paragraph ends pause.
    #[test]
    fn packing() {
        let out = chunks(&["a b. c d. e f. g h i j k l m.", "n o."], 4, 9);
        let summary: Vec<(&str, bool)> = out
            .iter()
            .map(|c| (c.text.as_str(), c.pause_after))
            .collect();
        assert_eq!(
            summary,
            [
                ("a b.", false),
                ("c d. e f.", false),
                // over the target, but under the max, so not split
                ("g h i j k l m.", true),
                ("n o.", true)
            ]
        );
        assert_eq!(out[2].tokens, 7);
    }

    /// Over-long sentences split at commas, then words; punctuation-only skipped.
    #[test]
    fn long_sentences() {
        let out = chunks(
            &["a b c, d e f, g h.", "— …", "one two three four five six"],
            1,
            3,
        );
        let texts: Vec<&str> = out.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            texts,
            ["a b c,", "d e f,", "g h.", "one two three", "four five six"]
        );
        assert!(out.iter().all(|c| c.tokens <= 3));
    }
}
