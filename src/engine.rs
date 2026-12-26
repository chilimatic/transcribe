//! Run Whisper (whisper.cpp) on decoded samples.
//!
//! With a VAD model, Silero finds the speech first. Speech spans closer than `MAX_GAP_SECS` are
//! merged into pieces. Pieces are packed into groups of up to `GROUP_MAX_SECS`, with each long
//! silence between them cut down to `GAP_FILL_SECS` of digital silence, and each group is one
//! Whisper call. Long silence, music and noise never reach Whisper, which otherwise invents text
//! such as "Thank you." there. Few, long calls keep the speed of a single call (one Whisper call
//! per piece was 1.8x slower), and `Group::to_original` maps the times back exactly.
//! whisper.cpp's built-in VAD is not used: it only runs in `whisper_full`, not in the
//! per-state `whisper_full_with_state` that whisper-rs calls.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperSegment, WhisperVadContext, WhisperVadContextParams,
    WhisperVadParams,
};

use crate::audio::SAMPLE_RATE;
use crate::format::Segment;

/// Speech spans closer than this are transcribed together, so the pause stays in the audio
/// and Whisper keeps the context. It is above the 2 s paragraph-break pause.
const MAX_GAP_SECS: usize = 3;
/// A long silence is replaced by this much silence. It stays above the 2 s paragraph-break
/// pause, but is too short for Whisper to hallucinate in.
const GAP_FILL_SECS: f32 = 2.5;
/// Audio per Whisper call. Language detection runs at the start of each call, and whisper.cpp's
/// working copies (padded samples, mel spectrogram) scale with it.
const GROUP_MAX_SECS: usize = 300;
/// Groups shorter than this reuse the previous group's language: detection on a few words is
/// unreliable.
const MIN_DETECT_SECS: usize = 3;
/// OpenAI Whisper's rule for dropping a window as non-speech: high no-speech probability and
/// low confidence in the decoded text.
const NO_SPEECH_THOLD: f32 = 0.6;
const LOGPROB_THOLD: f32 = -1.0;
/// Samples per whisper.cpp timestamp unit (centiseconds).
const SAMPLES_PER_CS: usize = SAMPLE_RATE / 100;

pub struct Engine {
    ctx: WhisperContext,
    vad: Option<WhisperVadContext>,
    threads: i32,
}

pub struct Transcript {
    pub segments: Vec<Segment>,
    /// Detected or given languages, most speech first. Empty if there was no speech.
    pub languages: Vec<String>,
}

impl Engine {
    pub fn new(model: &Path, use_gpu: bool, vad_model: Option<&Path>) -> Result<Self> {
        // About one thread per physical core. On a Ryzen 5800X, 8 threads ran ~30% faster than 16.
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .div_ceil(2) as i32;

        let mut params = WhisperContextParameters::default();
        params.use_gpu(use_gpu);
        if let Some(model_preset) = dtw_preset(model) {
            params.dtw_parameters(DtwParameters {
                mode: DtwMode::ModelPreset { model_preset },
                ..Default::default()
            });
        }
        let path = model.to_str().context("model path is not valid UTF-8")?;
        let ctx = WhisperContext::new_with_params(path, params)
            .with_context(|| format!("could not load model {}", model.display()))?;

        let vad = match vad_model {
            Some(p) => {
                let path = p.to_str().context("VAD model path is not valid UTF-8")?;
                let mut vp = WhisperVadContextParams::new();
                vp.set_n_threads(threads);
                // The VAD model is tiny; the CPU is fast enough and keeps VRAM for Whisper.
                vp.set_use_gpu(false);
                Some(
                    WhisperVadContext::new(path, vp)
                        .with_context(|| format!("could not load VAD model {}", p.display()))?,
                )
            }
            None => None,
        };
        Ok(Self { ctx, vad, threads })
    }

    /// `language` is an ISO code such as `en` or `de`. `None` detects it per group of speech.
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        progress: bool,
    ) -> Result<Transcript> {
        let pieces = match &mut self.vad {
            Some(vad) => {
                let mut vp = WhisperVadParams::new();
                vp.set_speech_pad(200);
                let spans: Vec<(usize, usize)> = vad
                    .segments_from_samples(vp, samples)
                    .context("voice activity detection failed")?
                    .map(|s| {
                        let to_sample =
                            |cs: f32| ((cs.max(0.0) as usize) * SAMPLES_PER_CS).min(samples.len());
                        (to_sample(s.start), to_sample(s.end))
                    })
                    .collect();
                merge_spans(&spans, MAX_GAP_SECS * SAMPLE_RATE)
            }
            None => std::iter::once(0..samples.len()).collect(),
        };

        let groups = pack(
            &pieces,
            GROUP_MAX_SECS * SAMPLE_RATE,
            (GAP_FILL_SECS * SAMPLE_RATE as f32) as usize,
        );
        let total: usize = groups.iter().map(|g| g.len).sum::<usize>().max(1);
        let bar = if progress {
            ProgressBar::new(100)
        } else {
            ProgressBar::hidden()
        };
        bar.set_style(
            ProgressStyle::with_template("  {bar:40} {pos}%  {elapsed}").expect("valid template"),
        );

        let mut state = self
            .ctx
            .create_state()
            .context("could not create Whisper state")?;
        let mut segments = Vec::new();
        let mut speech_by_lang: HashMap<String, usize> = HashMap::new();
        let mut last_lang: Option<String> = None;
        let mut done = 0usize;

        for group in &groups {
            let audio = group.audio(samples);
            let lang: Option<String> = match language {
                Some(l) => Some(l.to_string()),
                None if group.len < MIN_DETECT_SECS * SAMPLE_RATE => last_lang.clone(),
                None => None,
            };

            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
            params.set_n_threads(self.threads);
            params.set_language(Some(lang.as_deref().unwrap_or("auto")));
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_special(false);
            params.set_print_timestamps(false);
            params.set_suppress_blank(true);
            params.set_suppress_nst(true);
            params.set_no_speech_thold(NO_SPEECH_THOLD);
            // Segment times from whisper.cpp swallow pauses. DTW token times are exact.
            params.set_token_timestamps(true);

            let (cb_bar, base, len) = (bar.clone(), done, group.len);
            params.set_progress_callback_safe(move |p: i32| {
                let within = len * p.clamp(0, 100) as usize / 100;
                cb_bar.set_position(((base + within) * 100 / total) as u64);
            });

            state.full(params, &audio).context("transcription failed")?;
            drop(audio);
            done += group.len;

            let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state())
                .unwrap_or("unknown")
                .to_string();
            let to_original = |cs: i64| {
                let packed = cs.max(0) as usize * SAMPLES_PER_CS;
                (group.to_original(packed) / SAMPLES_PER_CS) as i64
            };
            let mut group_has_text = false;
            for seg in state.as_iter() {
                let stats = segment_stats(&seg);
                if seg.no_speech_probability() > NO_SPEECH_THOLD
                    && stats.avg_logprob < LOGPROB_THOLD
                {
                    continue;
                }
                let (start, end) = stats
                    .span
                    .unwrap_or((seg.start_timestamp(), seg.end_timestamp()));
                let text = seg
                    .to_str_lossy()
                    .context("could not read segment text")?
                    .into_owned();
                group_has_text |= text.chars().any(char::is_alphanumeric);
                segments.push(Segment {
                    start_cs: to_original(start),
                    end_cs: to_original(end),
                    text,
                });
            }
            if group_has_text {
                *speech_by_lang.entry(detected.clone()).or_default() += group.len;
                last_lang = Some(detected);
            }
        }
        bar.finish_and_clear();

        let mut languages: Vec<(String, usize)> = speech_by_lang.into_iter().collect();
        languages.sort_by(|a, b| b.1.cmp(&a.1));
        Ok(Transcript {
            segments,
            languages: languages.into_iter().map(|(l, _)| l).collect(),
        })
    }
}

/// Merge `(start, end)` sample spans whose gap is at most `max_gap` samples.
fn merge_spans(spans: &[(usize, usize)], max_gap: usize) -> Vec<Range<usize>> {
    let mut chunks: Vec<Range<usize>> = Vec::new();
    for &(start, end) in spans {
        if end <= start {
            continue;
        }
        match chunks.last_mut() {
            Some(last) if start <= last.end + max_gap => last.end = last.end.max(end),
            _ => chunks.push(start..end),
        }
    }
    chunks
}

/// One piece of original audio placed into a group's packed buffer.
#[derive(Debug, PartialEq)]
struct Piece {
    original: Range<usize>,
    packed_start: usize,
}

/// Pieces of speech that go to Whisper as one buffer, with silence between them.
#[derive(Debug, PartialEq)]
struct Group {
    pieces: Vec<Piece>,
    gap_fill: usize,
    /// Length of the packed buffer in samples.
    len: usize,
}

impl Group {
    fn audio(&self, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for (i, piece) in self.pieces.iter().enumerate() {
            if i > 0 {
                out.resize(out.len() + self.gap_fill, 0.0);
            }
            out.extend_from_slice(&samples[piece.original.clone()]);
        }
        out
    }

    /// Map a sample index in the packed buffer back to the original audio. A position inside
    /// a gap fill maps to the nearer side: the end of the piece before it or the start of the
    /// piece after it. So a segment that starts early in the fill keeps its pause before it.
    fn to_original(&self, packed: usize) -> usize {
        let i = self
            .pieces
            .partition_point(|p| p.packed_start <= packed)
            .saturating_sub(1);
        let piece = &self.pieces[i];
        let piece_end = piece.packed_start + piece.original.len();
        if packed >= piece_end
            && let Some(next) = self.pieces.get(i + 1)
            && next.packed_start - packed < packed - piece_end
        {
            return next.original.start;
        }
        (piece.original.start + packed.saturating_sub(piece.packed_start)).min(piece.original.end)
    }
}

/// Pack pieces into groups whose packed length stays within `max_len` samples. A single piece
/// longer than `max_len` gets a group of its own; Whisper handles long input by itself.
fn pack(pieces: &[Range<usize>], max_len: usize, gap_fill: usize) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for piece in pieces {
        let fits = groups
            .last()
            .is_some_and(|g| g.len + gap_fill + piece.len() <= max_len);
        if !fits {
            groups.push(Group {
                pieces: Vec::new(),
                gap_fill,
                len: 0,
            });
        }
        let group = groups.last_mut().expect("just pushed");
        if !group.pieces.is_empty() {
            group.len += gap_fill;
        }
        group.pieces.push(Piece {
            original: piece.clone(),
            packed_start: group.len,
        });
        group.len += piece.len();
    }
    groups
}

struct SegmentStats {
    /// DTW time of the first and last text token. `None` if DTW is off or no text token exists.
    span: Option<(i64, i64)>,
    /// Mean log-probability of the text tokens.
    avg_logprob: f32,
}

/// Special tokens such as `[_BEG_]` and `[_TT_150]` are skipped.
fn segment_stats(seg: &WhisperSegment<'_>) -> SegmentStats {
    let mut times = Vec::new();
    let (mut logprob_sum, mut n) = (0.0f32, 0usize);
    for token in (0..seg.n_tokens()).filter_map(|i| seg.get_token(i)) {
        let is_text = token
            .to_str_lossy()
            .is_ok_and(|s| !s.trim_start().starts_with("[_") && !s.trim().is_empty());
        if !is_text {
            continue;
        }
        logprob_sum += token.token_probability().max(1e-10).ln();
        n += 1;
        let t = token.token_data().t_dtw;
        if t >= 0 {
            times.push(t);
        }
    }
    SegmentStats {
        span: times.first().zip(times.last()).map(|(a, b)| (*a, *b)),
        avg_logprob: if n == 0 {
            f32::NEG_INFINITY
        } else {
            logprob_sum / n as f32
        },
    }
}

/// DTW needs the alignment heads of the exact model, so match the GGML file name.
fn dtw_preset(model: &Path) -> Option<DtwModelPreset> {
    let name = model.file_stem()?.to_str()?.to_ascii_lowercase();
    let name = name.strip_prefix("ggml-").unwrap_or(&name);
    let en = name.contains(".en");
    let preset = match () {
        _ if name.starts_with("large-v3-turbo") => DtwModelPreset::LargeV3Turbo,
        _ if name.starts_with("large-v3") => DtwModelPreset::LargeV3,
        _ if name.starts_with("large-v2") => DtwModelPreset::LargeV2,
        _ if name.starts_with("large-v1") => DtwModelPreset::LargeV1,
        _ if name.starts_with("medium") => {
            if en {
                DtwModelPreset::MediumEn
            } else {
                DtwModelPreset::Medium
            }
        }
        _ if name.starts_with("small") => {
            if en {
                DtwModelPreset::SmallEn
            } else {
                DtwModelPreset::Small
            }
        }
        _ if name.starts_with("base") => {
            if en {
                DtwModelPreset::BaseEn
            } else {
                DtwModelPreset::Base
            }
        }
        _ if name.starts_with("tiny") => {
            if en {
                DtwModelPreset::TinyEn
            } else {
                DtwModelPreset::Tiny
            }
        }
        _ => return None,
    };
    Some(preset)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preset(file: &str) -> Option<DtwModelPreset> {
        dtw_preset(Path::new(file))
    }

    #[test]
    fn merge_spans_joins_close_spans_only() {
        let spans = [(0, 10), (12, 20), (40, 50), (51, 51), (52, 60)];
        assert_eq!(merge_spans(&spans, 5), vec![0..20, 40..60]);
        assert_eq!(merge_spans(&spans, 0), vec![0..10, 12..20, 40..50, 52..60]);
        assert!(merge_spans(&[], 5).is_empty());
    }

    #[test]
    fn pack_groups_pieces_and_maps_times_back() {
        // Pieces at 100..200, 1000..1100, 5000..5300; gap fill 10; max group length 230.
        let groups = pack(&[100..200, 1000..1100, 5000..5300], 230, 10);
        assert_eq!(groups.len(), 2);
        let g = &groups[0];
        assert_eq!(g.len, 100 + 10 + 100);
        assert_eq!(g.to_original(0), 100);
        assert_eq!(g.to_original(99), 199);
        assert_eq!(
            g.to_original(102),
            200,
            "early in the gap fill: end of previous piece"
        );
        assert_eq!(
            g.to_original(108),
            1000,
            "late in the gap fill: start of next piece"
        );
        assert_eq!(g.to_original(110), 1000);
        assert_eq!(g.to_original(150), 1040);
        // The 300-sample piece is longer than the max and gets its own group.
        assert_eq!(groups[1].len, 300);
        assert_eq!(groups[1].to_original(0), 5000);

        let samples: Vec<f32> = (0..6000).map(|i| i as f32).collect();
        let audio = g.audio(&samples);
        assert_eq!(audio.len(), g.len);
        assert_eq!(audio[0], 100.0);
        assert_eq!(audio[100..110], [0.0; 10]);
        assert_eq!(audio[110], 1000.0);
    }

    #[test]
    fn dtw_preset_matches_ggml_file_names() {
        assert!(matches!(
            preset("/x/ggml-large-v3-turbo-q5_0.bin"),
            Some(DtwModelPreset::LargeV3Turbo)
        ));
        assert!(matches!(
            preset("ggml-large-v3.bin"),
            Some(DtwModelPreset::LargeV3)
        ));
        assert!(matches!(
            preset("ggml-small.en.bin"),
            Some(DtwModelPreset::SmallEn)
        ));
        assert!(matches!(
            preset("ggml-medium-q5_0.bin"),
            Some(DtwModelPreset::Medium)
        ));
        assert!(matches!(
            preset("ggml-tiny.bin"),
            Some(DtwModelPreset::Tiny)
        ));
        assert!(preset("my-finetune.bin").is_none());
    }
}
