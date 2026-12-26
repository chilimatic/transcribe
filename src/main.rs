mod audio;
mod engine;
mod format;
mod model;

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::Parser;

/// `.ts` (MPEG transport stream) is left out on purpose: it collides with TypeScript sources.
/// Pass such files explicitly; explicit files are taken whatever their extension.
const MEDIA_EXTENSIONS: &[&str] = &[
    "mp3", "wav", "m4a", "aac", "flac", "ogg", "oga", "opus", "wma", "aiff", "amr", "mp4", "m4v",
    "mkv", "webm", "mov", "avi", "wmv", "flv", "mpg", "mpeg", "mts", "m2ts", "3gp",
];

/// Turn the speech in video and audio files into readable text, locally with Whisper.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Media files or directories (directories are searched recursively; hidden entries and
    /// symlinked directories are skipped)
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Write .txt files into this directory instead of next to each input
    #[arg(short, long)]
    output_dir: Option<PathBuf>,

    /// Model name (tiny, base, small, medium, large-v3, large-v3-turbo, large-v3-turbo-q5_0,
    /// or an .en variant such as small.en) or a path to a .bin file
    #[arg(short, long, default_value = "large-v3-turbo-q5_0")]
    model: String,

    /// Spoken language as an ISO code, for example en or de. Default: detect per group of speech (up to 5 minutes)
    #[arg(short, long)]
    language: Option<String>,

    /// Audio stream to transcribe, counted from 0 (for films with several audio tracks)
    #[arg(short, long)]
    audio_stream: Option<usize>,

    /// Run on the CPU only, even if a GPU is available
    #[arg(long)]
    cpu: bool,

    /// Send all audio to Whisper instead of only the speech found by voice-activity detection.
    /// Long silence or music may then come out as invented text
    #[arg(long)]
    no_vad: bool,

    /// Print the text to stdout instead of writing .txt files
    #[arg(long)]
    stdout: bool,

    /// Transcribe again even if an up-to-date .txt exists
    #[arg(short, long)]
    force: bool,

    /// Show whisper.cpp and GPU log output
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// Returns `Ok(false)` if at least one input failed.
fn run() -> Result<bool> {
    let args = Args::parse();
    if !args.verbose {
        // Routes whisper.cpp/ggml logs into the (absent) Rust log backend, which silences them.
        whisper_rs::install_logging_hooks();
    }
    if let Some(lang) = &args.language
        && lang != "auto"
        && whisper_rs::get_lang_id(lang).is_none()
    {
        bail!("unknown language code `{lang}`. Use an ISO 639-1 code such as en, de or fr");
    }
    audio::check_ffmpeg()?;

    let inputs = collect_inputs(&args.inputs)?;
    if inputs.is_empty() {
        bail!("no media files found");
    }
    if let Some(dir) = &args.output_dir {
        fs::create_dir_all(dir).with_context(|| format!("could not create {}", dir.display()))?;
    }

    let all_jobs: Vec<(PathBuf, PathBuf)> = inputs
        .into_iter()
        .map(|input| {
            let out = output_path(&input, args.output_dir.as_deref());
            (input, out)
        })
        .collect();
    if !args.stdout {
        check_output_paths(&all_jobs)?;
    }
    let jobs: Vec<(PathBuf, PathBuf)> = all_jobs
        .into_iter()
        .filter(|(input, out)| {
            let skip = !args.stdout && !args.force && is_up_to_date(input, out);
            if skip {
                eprintln!(
                    "skip {} ({} is up to date; --force redoes it)",
                    input.display(),
                    out.display()
                );
            }
            !skip
        })
        .collect();
    if jobs.is_empty() {
        return Ok(true);
    }

    let model_path = model::whisper_model(&args.model)?;
    let vad_path = if args.no_vad {
        None
    } else {
        Some(model::vad_model()?)
    };
    let mut engine = engine::Engine::new(&model_path, !args.cpu, vad_path.as_deref())?;

    // A progress bar on stderr garbles a pager reading our stdout (`--stdout | less`).
    let progress =
        std::io::stderr().is_terminal() && (!args.stdout || std::io::stdout().is_terminal());
    let many = jobs.len() > 1;
    let mut all_ok = true;
    for (i, (input, out)) in jobs.iter().enumerate() {
        eprintln!("[{}/{}] {}", i + 1, jobs.len(), input.display());
        match transcribe_one(&mut engine, input, &args, progress) {
            Ok(text) if args.stdout => {
                let mut stdout = std::io::stdout().lock();
                if many {
                    let _ = writeln!(stdout, "==> {} <==", input.display());
                }
                let _ = write!(stdout, "{text}");
                if many {
                    let _ = writeln!(stdout);
                }
                let _ = stdout.flush();
            }
            Ok(text) => match write_atomic(out, &text) {
                Ok(()) => eprintln!("  wrote {}", out.display()),
                Err(e) => {
                    eprintln!("  error: could not write {}: {e}", out.display());
                    all_ok = false;
                }
            },
            Err(e) => {
                eprintln!("  error: {e:#}");
                all_ok = false;
            }
        }
    }
    Ok(all_ok)
}

fn transcribe_one(
    engine: &mut engine::Engine,
    input: &Path,
    args: &Args,
    progress: bool,
) -> Result<String> {
    let streams = audio::audio_stream_count(input)?;
    match args.audio_stream {
        Some(n) if streams > 0 && n >= streams => {
            bail!(
                "--audio-stream {n} does not exist; the file has {streams} audio stream(s), numbered from 0"
            )
        }
        None if streams > 1 => eprintln!(
            "  note: {streams} audio streams; using ffmpeg's default. Pick one with --audio-stream 0..{}",
            streams - 1
        ),
        _ => {}
    }
    let samples = audio::load(input, args.audio_stream)?;
    eprintln!("  audio {}", audio::duration_label(samples.len()));
    let t = engine.transcribe(&samples, args.language.as_deref(), progress)?;
    drop(samples);
    let text = format::paragraphs(&t.segments);
    if text.is_empty() {
        eprintln!("  note: no speech found");
    } else {
        eprintln!("  language: {}", t.languages.join(", "));
    }
    Ok(text)
}

/// Files are taken as given. Directories are searched recursively for media extensions,
/// skipping hidden entries and symlinked directories (which could loop or duplicate work).
/// The same file reached twice (e.g. `a.wav a.wav`) is kept once.
fn collect_inputs(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut stack = vec![path.clone()];
            let mut in_dir = Vec::new();
            while let Some(dir) = stack.pop() {
                for entry in fs::read_dir(&dir)
                    .with_context(|| format!("could not read {}", dir.display()))?
                {
                    let entry = entry?;
                    if entry.file_name().to_string_lossy().starts_with('.') {
                        continue;
                    }
                    let kind = entry.file_type()?;
                    let p = entry.path();
                    if kind.is_dir() {
                        stack.push(p);
                    } else if is_media(&p) && (kind.is_file() || p.is_file()) {
                        in_dir.push(p);
                    }
                }
            }
            in_dir.sort();
            found.extend(in_dir);
        } else if path.is_file() {
            found.push(path.clone());
        } else {
            bail!("not found: {}", path.display());
        }
    }
    let mut seen = HashSet::new();
    found.retain(|p| seen.insert(fs::canonicalize(p).unwrap_or_else(|_| p.clone())));
    Ok(found)
}

fn is_media(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| MEDIA_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

fn output_path(input: &Path, output_dir: Option<&Path>) -> PathBuf {
    let txt = input.with_extension("txt");
    match output_dir {
        Some(dir) => dir.join(txt.file_name().expect("input is a file")),
        None => txt,
    }
}

fn is_up_to_date(input: &Path, out: &Path) -> bool {
    let mtime = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
    matches!((mtime(input), mtime(out)), (Some(i), Some(o)) if o >= i)
}

/// Checks run before the model loads, so no transcription work is thrown away:
/// - two inputs must not write the same `.txt` (e.g. `talk.mp4` and `talk.mkv`),
/// - an input must never be its own output (e.g. `notes.txt` given as input),
/// - every output directory must be writable.
fn check_output_paths(jobs: &[(PathBuf, PathBuf)]) -> Result<()> {
    let mut seen: HashMap<&Path, &Path> = HashMap::new();
    let mut dirs: HashSet<PathBuf> = HashSet::new();
    for (input, out) in jobs {
        if input == out {
            bail!(
                "{} would be overwritten by its own transcript",
                input.display()
            );
        }
        if let Some(other) = seen.insert(out, input) {
            bail!(
                "{} and {} would both write {}. Transcribe them separately or rename one",
                other.display(),
                input.display(),
                out.display()
            );
        }
        let dir = match out.parent() {
            Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
            _ => PathBuf::from("."),
        };
        dirs.insert(dir);
    }
    for dir in dirs {
        let probe = dir.join(format!(".transcribe-write-test-{}", std::process::id()));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)
            .with_context(|| format!("cannot write to {}", dir.display()))?;
        let _ = fs::remove_file(&probe);
    }
    Ok(())
}

/// Write to `<out>.part` and rename, so an interrupted run never leaves a truncated `.txt`
/// that a later run would skip as up to date. A leftover or planted `.part` (even a symlink)
/// is removed first, and `create_new` refuses to follow any link created in between.
fn write_atomic(out: &Path, text: &str) -> std::io::Result<()> {
    let mut part = out.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    match fs::remove_file(&part) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    fs::rename(&part, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh, empty directory under the system temp dir.
    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("transcribe-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"x").unwrap();
    }

    #[test]
    fn collect_skips_hidden_symlinked_dirs_and_non_media() {
        let d = temp_dir("collect");
        touch(&d.join("a.mp3"));
        touch(&d.join("sub/b.MKV"));
        touch(&d.join("notes.txt"));
        touch(&d.join("code.ts"));
        touch(&d.join(".hidden/c.mp3"));
        touch(&d.join("._d.mp3"));
        std::os::unix::fs::symlink(&d, d.join("sub/loop")).unwrap();

        let found = collect_inputs(std::slice::from_ref(&d)).unwrap();
        let names: Vec<_> = found
            .iter()
            .map(|p| p.strip_prefix(&d).unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a.mp3", "sub/b.MKV"]);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn collect_dedups_the_same_file() {
        let d = temp_dir("dedup");
        let f = d.join("a.wav");
        touch(&f);
        let found = collect_inputs(&[f.clone(), f.clone(), d.join("./a.wav")]).unwrap();
        assert_eq!(found, [f]);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn output_paths_reject_collisions_and_self_overwrite() {
        let d = temp_dir("outputs");
        let job = |name: &str| {
            let input = d.join(name);
            let out = output_path(&input, None);
            (input, out)
        };
        assert!(check_output_paths(&[job("a.mp4"), job("b.mp4")]).is_ok());
        let err = check_output_paths(&[job("t.mp4"), job("t.mkv")]).unwrap_err();
        assert!(err.to_string().contains("would both write"));
        let err = check_output_paths(&[job("notes.txt")]).unwrap_err();
        assert!(err.to_string().contains("its own transcript"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn output_path_uses_output_dir() {
        let out = output_path(Path::new("/media/x/talk.mp4"), Some(Path::new("/out")));
        assert_eq!(out, Path::new("/out/talk.txt"));
        assert_eq!(
            output_path(Path::new("talk.mp4"), None),
            Path::new("talk.txt")
        );
    }

    #[test]
    fn write_atomic_replaces_planted_part_symlink_without_following_it() {
        let d = temp_dir("atomic");
        let victim = d.join("victim");
        fs::write(&victim, b"keep").unwrap();
        let out = d.join("talk.txt");
        std::os::unix::fs::symlink(&victim, d.join("talk.txt.part")).unwrap();

        write_atomic(&out, "transcript\n").unwrap();
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
        assert_eq!(fs::read_to_string(&out).unwrap(), "transcript\n");
        assert!(!d.join("talk.txt.part").exists());
        fs::remove_dir_all(&d).unwrap();
    }
}
