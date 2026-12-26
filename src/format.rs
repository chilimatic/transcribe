//! Join Whisper's short segments into readable paragraphs.

/// One transcribed segment. Times are in centiseconds, as whisper.cpp reports them.
#[derive(Debug, Clone)]
pub struct Segment {
    pub start_cs: i64,
    pub end_cs: i64,
    pub text: String,
}

/// A pause longer than this starts a new paragraph (2 s).
const PAUSE_BREAK_CS: i64 = 200;
/// A paragraph at least this long breaks at the next sentence end.
const SOFT_MAX_CHARS: usize = 600;

/// Build paragraphs separated by a blank line. Returns an empty string if there is no speech.
pub fn paragraphs(segments: &[Segment]) -> String {
    let mut paras: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut last_end: Option<i64> = None;

    for seg in segments {
        let text = clean(&seg.text);
        // Drops `[BLANK_AUDIO]`-style markers and punctuation-only output such as `...`.
        if is_annotation(&text) || !text.chars().any(char::is_alphanumeric) {
            continue;
        }

        let long_pause = last_end.is_some_and(|end| seg.start_cs - end > PAUSE_BREAK_CS);
        let too_long = current.chars().count() >= SOFT_MAX_CHARS && ends_sentence(&current);
        if !current.is_empty() && (long_pause || too_long) {
            paras.push(std::mem::take(&mut current));
        }

        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&text);
        last_end = Some(seg.end_cs);
    }
    if !current.is_empty() {
        paras.push(current);
    }

    if paras.is_empty() {
        String::new()
    } else {
        let mut out = paras.join("\n\n");
        out.push('\n');
        out
    }
}

/// Trim and collapse all runs of whitespace to one space.
fn clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whisper marks non-speech as `[BLANK_AUDIO]`, `[Music]`, `(applause)` and so on.
fn is_annotation(text: &str) -> bool {
    (text.starts_with('[') && text.ends_with(']')) || (text.starts_with('(') && text.ends_with(')'))
}

fn ends_sentence(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', '»', '”', ')'])
        .ends_with(['.', '!', '?', '…'])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start_s: f64, end_s: f64, text: &str) -> Segment {
        Segment {
            start_cs: (start_s * 100.0) as i64,
            end_cs: (end_s * 100.0) as i64,
            text: text.to_string(),
        }
    }

    #[test]
    fn empty_input_gives_empty_output() {
        assert_eq!(paragraphs(&[]), "");
    }

    #[test]
    fn close_segments_join_into_one_paragraph() {
        let segs = [
            seg(0.0, 2.0, " Hello there."),
            seg(2.5, 4.0, "  How are   you? "),
        ];
        assert_eq!(paragraphs(&segs), "Hello there. How are you?\n");
    }

    #[test]
    fn long_pause_starts_new_paragraph() {
        let segs = [seg(0.0, 2.0, "First."), seg(4.5, 6.0, "Second.")];
        assert_eq!(paragraphs(&segs), "First.\n\nSecond.\n");
    }

    #[test]
    fn pause_of_exactly_two_seconds_does_not_break() {
        let segs = [seg(0.0, 2.0, "First."), seg(4.0, 6.0, "Second.")];
        assert_eq!(paragraphs(&segs), "First. Second.\n");
    }

    #[test]
    fn long_paragraph_breaks_only_after_sentence_end() {
        let long = "word ".repeat(130); // 650 chars, no sentence end
        let segs = [
            seg(0.0, 1.0, &long),
            seg(1.0, 2.0, "still same paragraph."),
            seg(2.0, 3.0, "New paragraph."),
        ];
        let out = paragraphs(&segs);
        let parts: Vec<&str> = out.trim_end().split("\n\n").collect();
        assert_eq!(parts.len(), 2);
        assert!(parts[0].ends_with("still same paragraph."));
        assert_eq!(parts[1], "New paragraph.");
    }

    #[test]
    fn annotations_and_blank_segments_are_dropped() {
        let segs = [
            seg(0.0, 1.0, "[BLANK_AUDIO]"),
            seg(1.0, 2.0, "   "),
            seg(2.0, 3.0, "(applause)"),
            seg(2.5, 2.8, " ... "),
            seg(3.0, 4.0, "Real words."),
        ];
        assert_eq!(paragraphs(&segs), "Real words.\n");
    }

    #[test]
    fn sentence_end_inside_quotes_counts() {
        assert!(ends_sentence("He said \"stop.\""));
        assert!(!ends_sentence("no end here"));
    }
}
