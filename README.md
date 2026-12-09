# MetalWhisper

Native macOS Whisper transcription powered by Metal GPU acceleration.

**Native macOS -- Metal GPU -- No Python required**

MetalWhisper is a complete port of [faster-whisper](https://github.com/SYSTRAN/faster-whisper) from Python to Objective-C++, using [CTranslate2](https://github.com/OpenNMT/CTranslate2) with a custom Metal backend for GPU inference on Apple Silicon.

- **Fast.** RTF 0.087 (tiny) to 0.136 (turbo) on Apple Silicon -- 7-11x faster than real-time
- **Native.** No Python, no FFmpeg, no Docker. One binary, zero runtime dependencies
- **Full-featured.** Word timestamps, VAD filtering, SRT/VTT/JSON output, 18 model aliases
- **Low memory.** ~200 MB peak for tiny, ~1 GB peak for turbo on 200s+ audio
- **Scriptable.** Pipe from ffmpeg, output JSON for `jq`, batch process directories

## Quick Start

```bash
# 1. Clone and set up dependencies
git clone <repo-url> metal-faster-whisper
cd metal-faster-whisper
./scripts/setup_dependencies.sh

# 2. Build
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(sysctl -n hw.logicalcpu)

# 3. Download a model and transcribe
./metalwhisper audio.mp3 --model turbo
```

The setup script downloads:
- **CTranslate2** (Metal/MPS build) — pre-built dylib + headers
- **ONNX Runtime** (arm64) — for Silero VAD
- **Silero VAD** model — voice activity detection

## CLI Usage

### Basic transcription

```bash
metalwhisper recording.wav --model turbo
```

### Subtitle generation

```bash
# SRT subtitles
metalwhisper lecture.mp3 --model turbo --output-format srt --output-dir ./subs

# WebVTT subtitles with word-level timestamps
metalwhisper lecture.mp3 --model turbo --output-format vtt --word-timestamps
```

### JSON output with word timestamps

```bash
metalwhisper interview.m4a --model large-v3 --json --word-timestamps
```

### VAD filtering

Voice activity detection skips silence, improving speed on audio with long pauses:

```bash
metalwhisper meeting.wav --model turbo --vad-filter --vad-model /path/to/silero_vad.onnx
```

### Model management

```bash
# List available model aliases
metalwhisper --list-models

# Download a model without transcribing
metalwhisper --model large-v3 --download --verbose
```

### Translate to English

```bash
metalwhisper french_audio.mp3 --model turbo --task translate
```

### Pipe from ffmpeg

```bash
ffmpeg -i video.mkv -ar 16000 -ac 1 -f wav - | metalwhisper --model turbo -
```

### Batch processing

```bash
metalwhisper *.mp3 --model turbo --output-format srt --output-dir ./output
```

### HTTP server (OpenAI-compatible)

`metalwhisper serve` keeps one model loaded and answers
`POST /v1/audio/transcriptions`, the same request as OpenAI's API,
whisper.cpp's `whisper-server` and speaches. That means any client written for
those works with it, such as a dictation button.

```bash
# On a Unix socket (owner-only, mode 0600), e.g. to forward over SSH:
metalwhisper serve --model turbo --listen ~/.whisper/stt.sock

# Or on a port (default 127.0.0.1:8000):
metalwhisper serve --model turbo --listen 8000

curl --unix-socket ~/.whisper/stt.sock -F file=@clip.m4a -F prompt="FileTree, Tetra" \
  localhost/v1/audio/transcriptions
# {"text":"Open the file tree."}
```

The request is a multipart form. `file` holds the audio. It can also carry
`prompt` (the initial prompt, for vocabulary), `language` (a code such as
`en`; the default comes from `--language`, else auto-detect) and
`response_format`, which is `json` (default, `{"text": ...}`) or `text`.
Errors use OpenAI's shape, `{"error": {"message": ...}}`. `GET /health`
answers once the model has loaded. The model loads before the server starts
listening.

#### Live transcription

For text while someone is still talking, open a stream and send raw audio as
it's recorded. Each answer carries the text so far: `committed` text won't
change, `partial` is a guess at the utterance still being spoken.

```bash
S=~/.whisper/stt.sock
id=$(curl -s --unix-socket $S -X POST localhost/v1/audio/streams | jq -r .id)
# 16 kHz mono signed 16-bit little-endian PCM, in pieces of any size:
curl -s --unix-socket $S --data-binary @piece.pcm localhost/v1/audio/streams/$id/audio
# {"id":"…","text":"Open the file","committed":"","partial":"Open the file","seconds":1.6,"done":false}
curl -s --unix-socket $S -X POST localhost/v1/audio/streams/$id/end
# {"id":"…","text":"Open the file tree.","committed":"Open the file tree.","partial":"","seconds":2.4,"done":true}
```

| Request | |
|---|---|
| `POST /v1/audio/streams` | Opens a stream (`201`). Optional multipart form with `prompt` and `language`. |
| `POST /v1/audio/streams/<id>/audio` | Appends PCM16 audio and answers with the current text. |
| `GET /v1/audio/streams/<id>` | The current text. |
| `POST /v1/audio/streams/<id>/end` | Transcribes what's left and answers with the final text (`"done": true`). |
| `DELETE /v1/audio/streams/<id>` | Cancels the stream. |

The server keeps only the current utterance's audio. After every 0.8 s of new
audio it re-transcribes that utterance as the partial. When Silero VAD hears
a 0.7 s pause it transcribes the utterance once more, commits the text and
starts the next utterance with the committed text as prompt context. An
utterance that runs past 20 s is cut at its last short silence. So the work
per step stays bounded however long the stream runs. Without the Silero model
(see `--vad-model`), pauses are found by loudness. Up to 4 streams can be
open; one untouched for 2 minutes is dropped. `GET /health` reports
`"streaming": true` and which VAD is in use.

Every step transcribes a padded 30 s window, so with a large model each one
costs the same couple of seconds however short the utterance. For snappier
live text, add a small model for the steps:

```bash
metalwhisper serve --model turbo --live-model small.en --language en --listen ~/.whisper/stt.sock
```

The small model then writes the `committed` and `partial` text while you
talk, and when the stream ends the main model transcribes the whole recording
(up to 10 minutes; longer streams keep the small model's text) for the final
answer. Both models stay loaded, so this costs the small model's memory on top.
`GET /health` reports `"live_model"`.

Requests are served concurrently, but transcriptions run one at a time. The default beam size is 1 (greedy) for
the lowest latency on short recordings; pass `--beam-size` to change it.
Other options: `--compute-type`, `--hotwords`, `--vad-filter`, `--verbose`
(logs each request, each stream step and the memory footprint), `--help`. WAV, M4A, MP3, FLAC and CAF decode natively.
WebM/Opus, which Chrome and Firefox record, needs `ffmpeg` on `PATH`.

### All CLI options

```
Usage: metalwhisper [OPTIONS] <input_file> [input_file2 ...]

Options:
  --model <path|alias>               Model path, alias, or HF repo ID (required)
  --language <code>                  Language code (default: auto-detect)
  --task <transcribe|translate>      Task (default: transcribe)
  --output-format <text|srt|vtt|json>  Output format (default: text)
  --output-dir <dir>                 Write output files to directory
  --compute-type <type>              auto, float32, float16, int8, int8_float16, int8_float32
  --beam-size <n>                    Beam size (default: 6)
  --word-timestamps                  Enable word-level timestamps
  --vad-filter                       Enable voice activity detection
  --vad-model <path>                 Path to Silero VAD ONNX model
  --initial-prompt <text>            Initial prompt text
  --hotwords <text>                  Hotwords to bias toward
  --no-condition-on-previous-text    Disable conditioning on previous text
  --temperature <t1,t2,...>          Fallback temperatures (default: 0.0,0.6)
  --json                             Shorthand for --output-format json
  --verbose                          Show per-segment output and timing on stderr
  --progress                         Show a live progress bar on stderr (TTY only)
  --list-models                      List available model aliases
  --download                         Download model without transcribing
  -                                  Read audio from stdin (WAV format)
```

## Framework API (Objective-C)

```objc
#import <MetalWhisper/MetalWhisper.h>

NSError *error = nil;

// Load model
MWTranscriber *transcriber = [[MWTranscriber alloc] initWithModelPath:@"/path/to/model"
                                                                error:&error];

// Configure options
MWTranscriptionOptions *opts = [MWTranscriptionOptions defaults];
opts.wordTimestamps = YES;
opts.beamSize = 6;

// Transcribe
MWTranscriptionInfo *info = nil;
NSArray<MWTranscriptionSegment *> *segments =
    [transcriber transcribeURL:[NSURL fileURLWithPath:@"audio.mp3"]
                      language:nil
                          task:@"transcribe"
                  typedOptions:opts
                segmentHandler:nil
                          info:&info
                         error:&error];

// Process results
NSLog(@"Language: %@ (%.1f%%)", info.language, info.languageProbability * 100);
for (MWTranscriptionSegment *seg in segments) {
    NSLog(@"[%.2f - %.2f] %@", seg.start, seg.end, seg.text);
    for (MWWord *word in seg.words) {
        NSLog(@"  %.2f-%.2f %@ (p=%.2f)", word.start, word.end, word.word, word.probability);
    }
}
```

### Streaming with segment handler

```objc
[transcriber transcribeURL:audioURL
                  language:nil
                      task:@"transcribe"
              typedOptions:opts
            segmentHandler:^(MWTranscriptionSegment *seg, BOOL *stop) {
                NSLog(@"[%.2f] %@", seg.start, seg.text);
                // Set *stop = YES to abort early
            }
                      info:&info
                     error:&error];
```

### Async transcription

```objc
[transcriber transcribeURL:audioURL
                  language:nil
                      task:@"transcribe"
              typedOptions:opts
            segmentHandler:nil
         completionHandler:^(NSArray *segments, MWTranscriptionInfo *info, NSError *err) {
             // Called on main queue
             if (err) { NSLog(@"Error: %@", err); return; }
             NSLog(@"Done: %lu segments", segments.count);
         }];
```

### Auto-download models

```objc
MWModelManager *mgr = [MWModelManager shared];
NSString *path = [mgr resolveModel:@"turbo" progress:nil error:&error];
// Downloads to ~/Library/Caches/MetalWhisper/models/ if not cached
```

## Framework API (Swift)

MetalWhisper ships as a standard macOS `.framework` — `import MetalWhisper` works out of the box after building with `build_framework.sh`. All Obj-C classes are bridged automatically; no bridging header is needed when using the framework bundle.

```swift
import MetalWhisper

// Resolve model (downloads on first use to ~/Library/Caches/MetalWhisper/models/)
let manager = MWModelManager.shared()
let modelPath = try manager.resolveModel("turbo", progress: { bytes, total, name in
    if total > 0 {
        print("\rDownloading \(name): \(Int(Double(bytes) / Double(total) * 100))%", terminator: "")
    }
})

// Load model
let transcriber = try MWTranscriber(modelPath: modelPath)

// Configure options
let opts = MWTranscriptionOptions.defaults()
opts.wordTimestamps = true
opts.beamSize = 6

// Transcribe
var info: MWTranscriptionInfo?
let segments = try transcriber.transcribeURL(
    URL(fileURLWithPath: "audio.mp3"),
    language: nil,                   // nil = auto-detect
    task: "transcribe",
    typedOptions: opts,
    segmentHandler: nil,
    info: &info
)

// Process results
if let info {
    print("Language: \(info.language) (\(String(format: "%.0f%%", info.languageProbability * 100)))")
    print("Duration: \(String(format: "%.1fs", info.duration))")
}
for seg in segments {
    print("[\(seg.start) - \(seg.end)] \(seg.text)")
    if let words = seg.words {
        for w in words {
            print("  \(w.start)-\(w.end) \(w.word) (p=\(String(format: "%.2f", w.probability)))")
        }
    }
}
```

### Async transcription with streaming

The completion-handler variant runs transcription on a background queue and delivers results on the main queue — ideal for SwiftUI / AppKit apps:

```swift
let opts = MWTranscriptionOptions.defaults()
opts.wordTimestamps = true
opts.vadFilter = true

transcriber.transcribeURL(
    audioURL,
    language: nil,
    task: "transcribe",
    typedOptions: opts,
    segmentHandler: { segment, _ in
        // Called on background queue — dispatch to main for UI updates
        print("[\(segment.start)] \(segment.text)")
    },
    completionHandler: { segments, info, error in
        // Called on main queue
        if let error { print("Error: \(error.localizedDescription)"); return }
        guard let segments else { return }
        print("Done: \(segments.count) segments")
    }
)
```

### Model management

```swift
let manager = MWModelManager.shared()

// Check if already downloaded
if manager.isModelCached("turbo") {
    print("turbo is cached")
}

// List cached models (returns [[String: Any]] with name, path, sizeBytes)
let cached = manager.listCachedModels()

// Delete a cached model
try manager.deleteCachedModel("tiny")

// List all available aliases
let aliases = MWModelManager.availableModels()  // ["tiny", "base", ..., "turbo"]
```

### Building the framework

```bash
./scripts/build_framework.sh

# Then compile Swift code against it:
swiftc -F build -framework MetalWhisper \
  -Xlinker -rpath -Xlinker build \
  transcribe.swift -o transcribe
```

See [`examples/swift-cli/`](examples/swift-cli/) for a complete CLI example and [`examples/TranscriberApp/`](examples/TranscriberApp/) for a SwiftUI app with drag-and-drop, streaming segments, and export.

## Supported Models

| Alias | HuggingFace Repo | Parameters | Notes |
|-------|-----------------|------------|-------|
| `tiny.en` | Systran/faster-whisper-tiny.en | 39M | English only |
| `tiny` | Systran/faster-whisper-tiny | 39M | Multilingual |
| `base.en` | Systran/faster-whisper-base.en | 74M | English only |
| `base` | Systran/faster-whisper-base | 74M | Multilingual |
| `small.en` | Systran/faster-whisper-small.en | 244M | English only |
| `small` | Systran/faster-whisper-small | 244M | Multilingual |
| `medium.en` | Systran/faster-whisper-medium.en | 769M | English only |
| `medium` | Systran/faster-whisper-medium | 769M | Multilingual |
| `large-v1` | Systran/faster-whisper-large-v1 | 1550M | |
| `large-v2` | Systran/faster-whisper-large-v2 | 1550M | |
| `large-v3` | Systran/faster-whisper-large-v3 | 1550M | Best accuracy |
| `large` | Systran/faster-whisper-large-v3 | 1550M | Alias for large-v3 |
| `turbo` | mobiuslabsgmbh/faster-whisper-large-v3-turbo | 809M | Best speed/accuracy |
| `large-v3-turbo` | mobiuslabsgmbh/faster-whisper-large-v3-turbo | 809M | Alias for turbo |
| `distil-large-v2` | Systran/faster-distil-whisper-large-v2 | ~756M | Distilled |
| `distil-large-v3` | Systran/faster-distil-whisper-large-v3 | ~756M | Distilled |
| `distil-medium.en` | Systran/faster-distil-whisper-medium.en | ~394M | English, distilled |
| `distil-small.en` | Systran/faster-distil-whisper-small.en | ~166M | English, distilled |

Models are CTranslate2-format weights downloaded from HuggingFace. You can also pass a local directory path or any HuggingFace repo ID directly.

## Performance

Benchmarked on Apple Silicon, Release build (-O2), Metal/MPS backend. Default: beam=6, temperatures=[0.0, 0.6].

| Model | Audio | Wall Time | RTF | Peak RSS |
|-------|-------|-----------|-----|----------|
| turbo (f16) | 11s (JFK) | 1.28s | 0.116 | ~1,016 MB |
| turbo (f16) | 203s (lecture) | 27.5s | 0.136 | ~1,016 MB |
| tiny (f16) | 30s | 2.6s | 0.087 | ~200 MB |

RTF = processing time / audio duration. Lower is better. Values below 1.0 mean faster than real-time.

**Competitive comparison (FLEURS, whisper-large-v3-turbo):**

| Implementation | RTF | Relative |
|----------------|-----|----------|
| MetalWhisper (CT2 Metal f16) | 0.121 | 1.0x (baseline) |
| mlx-whisper f16 | 0.217 | 1.8x slower |
| whisper.cpp F16 | 0.295 | 2.4x slower |
| OpenAI whisper f32 (CPU) | 0.309 | 2.6x slower |

**Float16 beam search note:** MetalWhisper defaults to beam=6 instead of the typical beam=5 because float16 beam search with narrow beams can suffer from premature hypothesis pruning. Beam=6 closes the quality gap to within 0.5 BLEU of float32 beam=4. For maximum speed, use `--beam-size 1` (greedy decoding avoids pruning entirely).

**Time breakdown per 30s chunk (turbo):**

| Phase | Time | Share |
|-------|------|-------|
| Mel spectrogram (vDSP) | ~11 ms | 0.9% |
| Encode (Metal GPU) | ~990 ms | 80% |
| Decode (Metal GPU) | ~200 ms | 16% |
| Other (prompt, split, tokenize) | ~30 ms | 2.4% |

See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for model selection guidance, parameter presets, and tuning tips.

## Build Requirements

- **macOS 14+** (Sonoma or later)
- **Apple Silicon** (M1, M2, M3, M4)
- **CMake 3.20+**
- **CTranslate2** with Metal backend (`libctranslate2.dylib`, built separately)
- **ONNX Runtime** (for Silero VAD; bundled in `third_party/`)

### Building CTranslate2

CTranslate2 must be built from source with Metal (MPS) support. See the [CTranslate2 documentation](https://opennmt.net/CTranslate2/installation.html) for build instructions.

### Building MetalWhisper

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(sysctl -n hw.logicalcpu)
```

This produces:
- `metalwhisper` -- CLI binary
- `libMetalWhisper.dylib` -- framework library

### Building with Nix

The flake (built on [numtide/blueprint](https://github.com/numtide/blueprint), files under `nix/`) fetches the same CTranslate2 Metal dylib and headers as the setup script, ONNX Runtime from nixpkgs and the Silero VAD model, then builds with CMake:

```bash
nix build                     # ./result/bin/metalwhisper
nix run . -- serve --model turbo --listen ~/.cache/metalwhisper/serve.sock
nix profile install .         # put metalwhisper on PATH
nix develop                   # cmake, ffmpeg and the dependencies, then:
cmake -B build $METALWHISPER_CMAKE_FLAGS && cmake --build build -j
nix flake check               # test_serve_http (runs on Linux too) + the package
```

The package is `aarch64-darwin` only. It wraps `metalwhisper` so the decoder uses nixpkgs' ffmpeg for formats AVFoundation can't read (webm); outside Nix, set `METALWHISPER_FFMPEG` to pick an ffmpeg, otherwise Homebrew/MacPorts paths and then `PATH` are searched. CMake options packagers can use: `-DMW_BUNDLE_DEPENDENCIES=OFF` (don't copy the CTranslate2/ONNX Runtime dylibs into the prefix), `-DMW_BUILD_TESTS=OFF`, `-DONNXRUNTIME_DIR=…`, `-DMW_VAD_MODEL=…` (installed to `share/metalwhisper/models`, where the CLI looks first).

## Project Structure

```
src/
  MetalWhisper.h          Umbrella header
  MWTranscriber.h/.mm     Core transcription engine
  MWTranscriptionOptions.h/.mm   Typed options (26 properties)
  MWAudioDecoder.h/.mm    AVFoundation audio decoding
  MWFeatureExtractor.h/.mm  Mel spectrogram via Accelerate/vDSP
  MWTokenizer.h/.mm       BPE tokenizer (reads tokenizer.json)
  MWVoiceActivityDetector.h/.mm  Silero VAD via ONNX Runtime
  MWModelManager.h/.mm    Model downloading and caching
  MWConstants.h           Shared constants
  MWHelpers.h/.mm         Internal utilities
cli/
  metalwhisper.mm         CLI entry point
  mw_cli_common.h/.mm     Helpers shared by the CLI and `serve`
  mw_serve.h/.mm          `metalwhisper serve`: sockets, requests, transcription
  serve/MWServeHTTP.*     HTTP/1.1 and multipart parsing (plain C++)
  serve/MWStreamSession.* Live transcription sessions and pause segmenting (plain C++)
tests/
  test_m*.mm              Test suites (~134 tests)
flake.nix, nix/           Nix flake (blueprint): package, devshell, checks
```

## Documentation

- [API Reference](docs/API.md) -- Public classes and methods
- [Performance Tuning](docs/PERFORMANCE.md) -- Model selection, compute types, benchmarks
- [Migration from faster-whisper](docs/MIGRATION.md) -- Python to MetalWhisper mapping
- [Man page](docs/man/metalwhisper.1) -- `man metalwhisper`

## Future Work

- Xcode project / Swift Package Manager integration
- Homebrew formula
- Code signing and notarization for binary distribution
- CI/CD pipeline
- ANE (Apple Neural Engine) acceleration
- Real-time microphone transcription
- Speaker diarization

## License

[MIT](LICENSE) -- Copyright (c) 2026 Vsevolod-Oparin
