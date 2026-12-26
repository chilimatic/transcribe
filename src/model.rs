//! Find a Whisper GGML model on disk, or download it once into the cache.
//!
//! Downloads come from a pinned Hugging Face revision. Known files are checked against their
//! published SHA-256, because whisper.cpp's C++ loader parses them.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use sha2::{Digest, Sha256};

const WHISPER_REPO: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1";
const VAD_REPO: &str =
    "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b";
const VAD_FILE: &str = "ggml-silero-v5.1.2.bin";

/// SHA-256 of the files at the pinned revisions (Hugging Face LFS object ids).
const KNOWN_SHA256: &[(&str, &str)] = &[
    (
        "ggml-tiny.bin",
        "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
    ),
    (
        "ggml-tiny.en.bin",
        "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f",
    ),
    (
        "ggml-base.bin",
        "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
    ),
    (
        "ggml-base.en.bin",
        "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
    ),
    (
        "ggml-small.bin",
        "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
    ),
    (
        "ggml-small.en.bin",
        "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d",
    ),
    (
        "ggml-medium.bin",
        "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
    ),
    (
        "ggml-medium.en.bin",
        "cc37e93478338ec7700281a7ac30a10128929eb8f427dda2e865faa8f6da4356",
    ),
    (
        "ggml-large-v3.bin",
        "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
    ),
    (
        "ggml-large-v3-turbo.bin",
        "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
    ),
    (
        "ggml-large-v3-turbo-q5_0.bin",
        "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    ),
    (
        VAD_FILE,
        "29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf",
    ),
];

/// `name_or_path` is a model name such as `small` or `large-v3-turbo-q5_0`, or a path to a
/// `.bin` file. It is only read as a path if it contains `/` or ends in `.bin`, so a stray file
/// in the current directory named like a model is never loaded by accident.
pub fn whisper_model(name_or_path: &str) -> Result<PathBuf> {
    if name_or_path.contains(['/', '\\']) || name_or_path.ends_with(".bin") {
        let path = Path::new(name_or_path);
        if !path.is_file() {
            bail!("model file not found: {name_or_path}");
        }
        return Ok(path.to_path_buf());
    }
    let file = format!("ggml-{name_or_path}.bin");
    cached(&file, &format!("{WHISPER_REPO}/{file}"))
}

/// The Silero voice-activity model (~1 MB), used to skip non-speech audio.
pub fn vad_model() -> Result<PathBuf> {
    cached(VAD_FILE, &format!("{VAD_REPO}/{VAD_FILE}"))
}

fn cache_dir() -> Result<PathBuf> {
    let dir = dirs::cache_dir()
        .context("no cache directory on this system")?
        .join("transcribe")
        .join("models");
    fs::create_dir_all(&dir).with_context(|| format!("could not create {}", dir.display()))?;
    Ok(dir)
}

fn cached(file: &str, url: &str) -> Result<PathBuf> {
    let dest = cache_dir()?.join(file);
    if dest.is_file() {
        return Ok(dest);
    }
    let expected = KNOWN_SHA256
        .iter()
        .find(|(f, _)| *f == file)
        .map(|(_, h)| *h);
    if expected.is_none() {
        eprintln!("note: {file} has no known checksum; it is downloaded unverified");
    }
    eprintln!("Downloading {file} (one time only)...");
    download(url, &dest, expected).with_context(|| format!("download of {url} failed"))?;
    Ok(dest)
}

/// Download to `<dest>.part`, verify, then rename, so a bad download never looks complete.
fn download(url: &str, dest: &Path, expected_sha256: Option<&str>) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        // A total budget, not an idle timeout: 2 h covers large-v3 (2.9 GB) at ~0.4 MB/s and
        // still ends a download that stalls forever.
        .timeout_recv_body(Some(Duration::from_secs(2 * 3600)))
        .build()
        .into();
    let resp = match agent.get(url).call() {
        Ok(r) => r,
        Err(ureq::Error::StatusCode(404)) => bail!("no such model (HTTP 404)"),
        Err(e) => return Err(e.into()),
    };
    let total: u64 = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .context("server sent no Content-Length, so completeness cannot be checked")?;

    let bar = ProgressBar::new(total);
    bar.set_style(
        ProgressStyle::with_template("{bar:40} {bytes}/{total_bytes} {bytes_per_sec} eta {eta}")
            .expect("valid template"),
    );

    let part = dest.with_extension("bin.part");
    let _ = fs::remove_file(&part);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)?;
    let mut writer = HashingWriter {
        inner: BufWriter::new(file),
        hasher: Sha256::new(),
    };
    let mut reader = bar.wrap_read(resp.into_body().into_reader());
    let copied = io::copy(&mut reader as &mut dyn Read, &mut writer);
    bar.finish_and_clear();
    let result = copied.map_err(anyhow::Error::from).and_then(|written| {
        writer.inner.flush()?;
        if written != total {
            bail!("incomplete download: got {written} of {total} bytes");
        }
        if let Some(expected) = expected_sha256 {
            let actual = hex(&writer.hasher.finalize_reset());
            if actual != expected {
                bail!("checksum mismatch: expected {expected}, got {actual}");
            }
        }
        Ok(())
    });
    if result.is_err() {
        let _ = fs::remove_file(&part);
        return result;
    }
    fs::rename(&part, dest)?;
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct HashingWriter {
    inner: BufWriter<File>,
    hasher: Sha256,
}

impl Write for HashingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
