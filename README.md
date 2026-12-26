# transcribe

Turn the speech in video and audio files into readable text. Everything runs locally with
[whisper.cpp](https://github.com/ggml-org/whisper.cpp). After the first run, no network is needed.

## Requirements

- Rust (stable) to build.
- `ffmpeg` and `ffprobe` at run time. They decode every audio and video format.
- To build with GPU support (default): `cmake`, `clang`, Vulkan headers and `glslc` (`vulkan-headers`, `shaderc`).
  The GPU backend is Vulkan, so it works on older NVIDIA cards such as the GTX 1060 that CUDA 13 no longer supports.
  Build without the GPU: `cargo install --path . --no-default-features`.

## Install

```sh
# Arch / Manjaro
sudo pacman -S ffmpeg cmake clang vulkan-headers shaderc
# Debian / Ubuntu
sudo apt install ffmpeg cmake clang libvulkan-dev glslc

cargo install --git https://github.com/chilimatic/transcribe
```

From a local checkout: `cargo install --path .`

## Use

```sh
transcribe lecture.mp4                 # writes lecture.txt next to the file
transcribe ~/Podcasts -o ~/transcripts # all media in a folder, recursively
transcribe talk.mkv --stdout | less    # read directly
transcribe interview.m4a -l de         # force the language
transcribe film.mkv -a 1               # second audio track (counted from 0)
```

The first run downloads the Whisper model (~550 MB) and the Silero voice-activity model (~1 MB) into
`~/.cache/transcribe/models/`. Downloads come from a pinned Hugging Face revision and are checked
against their SHA-256.

## How it works

1. `ffmpeg` decodes the audio to 16 kHz mono. Only local files are opened, and at most 12 hours per file.
2. Silero voice-activity detection finds the speech. Long silence, music and noise are cut out, because
   Whisper invents text there (typically "Thank you."). `--no-vad` turns this off.
3. Whisper transcribes the speech in groups of up to 5 minutes. The language is detected per group,
   so a recording that switches language is handled per group, not per sentence.
4. The text is joined into paragraphs. A new paragraph starts after a pause longer than 2 seconds, or
   after about 600 characters at the next sentence end.

## Files and folders

- A folder is searched recursively for media files. Hidden entries and symlinked folders are skipped.
  `.ts` files are not picked up from folders (they are usually TypeScript); pass them by name.
- A file whose `.txt` is newer than the file itself is skipped. Use `--force` to redo it, for example
  after changing `--model`.
- The run stops before any work if two inputs would write the same `.txt` (for example `talk.mp4`
  and `talk.mkv` in one folder), or if an output folder is not writable.
- If a file has several audio streams, the tool says so and uses ffmpeg's default (the one with the
  most channels). Pick another with `--audio-stream N`.

## Models

| `--model`                       | Size   | Notes                          |
|---------------------------------|--------|--------------------------------|
| `small`                         | 466 MB | fastest usable                 |
| `large-v3-turbo-q5_0` (default) | 547 MB | good accuracy, fast            |
| `large-v3-turbo`                | 1.5 GB | same model, no quantization    |
| `large-v3`                      | 2.9 GB | most accurate, slowest         |

`.en` variants (`small.en`, `medium.en`, ...) are English-only and slightly better at English.
Any `ggml-*.bin` file also works: `--model /path/to/model.bin`.

## Options

`--cpu` runs without the GPU. `--verbose` shows whisper.cpp logs, including which GPU it uses.
See `transcribe --help`.

## Known limits

- Ctrl-C loses the file in progress; finished files are kept, and a rerun skips them.
- Whisper can drop words when the exact same sentence is spoken twice in a row.

## License

MIT. See [LICENSE](LICENSE).
