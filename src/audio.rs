//! Decode any audio or video file to 16 kHz mono f32 samples with the system `ffmpeg`.

use std::io::{ErrorKind, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;

use anyhow::{Context, Result, bail};

/// Sample rate that Whisper expects.
pub const SAMPLE_RATE: usize = 16_000;

/// Longest audio decoded from one file. This caps memory (~230 MB per hour of samples) when a
/// small file decodes to an enormous duration, for example hours of compressed silence.
pub const MAX_HOURS: usize = 12;

/// Only local files may be opened. Without this, a file that is really a playlist (HLS, concat)
/// could make ffmpeg fetch URLs.
const PROTOCOLS: [&str; 2] = ["-protocol_whitelist", "file"];

const FFMPEG_MISSING: &str =
    "`ffmpeg` not found. Install it, for example `sudo pacman -S ffmpeg` (includes ffprobe)";

/// Decode while ffmpeg runs, so no second raw byte copy is held. `stream` selects the N-th
/// audio stream (0-based). `None` lets ffmpeg choose (the one with the most channels).
pub fn load(path: &Path, stream: Option<usize>) -> Result<Vec<f32>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error"])
        .args(PROTOCOLS)
        .arg("-i")
        .arg(path);
    if let Some(n) = stream {
        cmd.args(["-map", &format!("0:a:{n}")]);
    }
    let max_secs = (MAX_HOURS * 3600 + 1).to_string();
    cmd.args([
        "-vn", "-t", &max_secs, "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ]);

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            ErrorKind::NotFound => anyhow::anyhow!(FFMPEG_MISSING),
            _ => anyhow::Error::new(e).context("could not start ffmpeg"),
        })?;

    // Drain stderr on its own thread so a chatty ffmpeg cannot block on a full pipe.
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let stderr_thread = thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });

    let mut stdout = child.stdout.take().expect("stdout is piped");
    let mut samples = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut filled = 0;
    loop {
        let n = stdout
            .read(&mut buf[filled..])
            .context("could not read ffmpeg output")?;
        if n == 0 {
            break;
        }
        let total = filled + n;
        let whole = total - total % 4;
        samples.extend(
            buf[..whole]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        );
        buf.copy_within(whole..total, 0);
        filled = total - whole;
    }
    // The Vec grew by doubling; give back the unused capacity.
    samples.shrink_to_fit();

    let status = child.wait().context("ffmpeg did not exit")?;
    let stderr = stderr_thread.join().unwrap_or_default();
    if !status.success() {
        // ffmpeg repeats the cause over several lines; the last one is the summary.
        let reason = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .map_or_else(|| status.to_string(), |l| l.trim().to_string());
        bail!("ffmpeg could not decode the file: {reason}");
    }
    if samples.is_empty() {
        bail!("the file has no audio track");
    }
    if samples.len() > MAX_HOURS * 3600 * SAMPLE_RATE {
        bail!("the audio is longer than {MAX_HOURS} hours; split the file first");
    }
    Ok(samples)
}

/// Number of audio streams in the file, from `ffprobe`.
pub fn audio_stream_count(path: &Path) -> Result<usize> {
    let output = Command::new("ffprobe")
        .args(["-v", "error"])
        .args(PROTOCOLS)
        .args([
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            "-i",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| match e.kind() {
            ErrorKind::NotFound => anyhow::anyhow!(FFMPEG_MISSING),
            _ => anyhow::Error::new(e).context("could not start ffprobe"),
        })?;
    // A failing probe is not fatal: `load` reports the real decode error.
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count())
}

/// Format a sample count as `h:mm:ss` or `m:ss`.
pub fn duration_label(samples: usize) -> String {
    let secs = samples / SAMPLE_RATE;
    let (h, m, s) = (secs / 3600, (secs / 60) % 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// Fail early, before a long model download, if ffmpeg or ffprobe is missing.
pub fn check_ffmpeg() -> Result<()> {
    for tool in ["ffmpeg", "ffprobe"] {
        Command::new(tool)
            .arg("-version")
            .output()
            .map_err(|_| anyhow::anyhow!(FFMPEG_MISSING))?;
    }
    Ok(())
}
