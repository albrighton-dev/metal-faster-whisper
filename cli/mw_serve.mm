// cli/mw_serve.mm — `metalwhisper serve`: an OpenAI-compatible transcription server.
// Manual retain/release (-fno-objc-arc)
//
// Keeps one model loaded and answers POST /v1/audio/transcriptions (multipart
// form: file, plus optional prompt, language and response_format), the same
// shape as OpenAI's API, whisper.cpp's whisper-server and speaches. It listens
// on a Unix socket (to forward over SSH with `ssh -R`) or a TCP port.
//
// Live transcription: /v1/audio/streams sessions take 16 kHz PCM16 audio in
// pieces and answer with committed + partial text (serve/MWStreamSession.hpp
// has the protocol and the segmenting rules). With --live-model, a smaller
// model writes that text as you talk, and the main model transcribes the
// whole recording once the stream ends, for the final text.
//
// Queues:
//   - each connection is served on a concurrent queue (at most
//     kMaxConnections at once), so a stream's audio keeps flowing while a
//     transcription runs;
//   - gModelQueue (serial) runs every transcription and VAD call, on both
//     models: MWTranscriber is not safe for concurrent transcriptions (see
//     MWTranscriber.h, Fix H2), and both models share CTranslate2's Metal
//     allocator, which an encode clears;
//   - gStateQueue (serial) owns the stream sessions. The model queue may
//     dispatch_sync onto it; it never waits on the model queue.
//
// HTTP and multipart parsing live in serve/MWServeHTTP.cpp, stream sessions
// in serve/MWStreamSession.cpp (plain C++, tested by tests/test_serve_*.cpp).

#import <Foundation/Foundation.h>
#import "MWTranscriber.h"
#import "MWAudioDecoder.h"
#import "MWVoiceActivityDetector.h"
#import "mw_cli_common.h"
#import "mw_serve.h"

#include "serve/MWServeHTTP.hpp"
#include "serve/MWStreamSession.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <mach/mach.h>
#include <map>
#include <memory>
#include <netdb.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <vector>

using namespace mwserve;

// MWHelpers.h: turns on the library's MWLog lines (generate failures etc.).
extern BOOL MWDebugLoggingEnabled;

namespace {

/// Listen address when --listen is not given.
const char kDefaultListen[] = "127.0.0.1:8000";

/// Connections that may wait while one request is served.
constexpr int kListenBacklog = 16;

/// How long a client may take to send its request (and to read the answer)
/// before we drop it, so one stalled client can't hold the serial queue.
constexpr int kSocketTimeoutSeconds = 30;

/// recv() buffer size.
constexpr size_t kReadChunkBytes = 64 * 1024;

/// Default beam size for serve: greedy decoding. Short dictation wants the
/// lowest latency, and the README notes greedy also avoids float16's
/// narrow-beam pruning issue. --beam-size overrides it.
constexpr NSUInteger kServeDefaultBeamSize = 1;

/// Largest --beam-size accepted, as for the main CLI.
constexpr long kMaxBeamSize = 100;

/// Mode of the Unix socket: owner only, since anyone who can connect can
/// make the GPU transcribe.
constexpr mode_t kSocketMode = 0600;

/// Mode for a socket's parent directory that we create.
constexpr mode_t kSocketDirMode = 0700;

/// Connections served at once. More wait in the listen backlog.
constexpr long kMaxConnections = 16;

/// Live transcription sessions open at once; more get 429.
constexpr size_t kMaxStreams = 4;

/// A stream nobody has touched for this long is dropped (client vanished).
constexpr double kStreamIdleSeconds = 120;

/// How often idle streams are swept.
constexpr int64_t kStreamSweepSeconds = 30;

/// Random bytes in a stream id (printed as 32 hex characters).
constexpr size_t kStreamIdBytes = 16;

struct ServeOptions {
    std::string model;
    std::string listen = kDefaultListen;
    MWComputeType computeType = MWComputeTypeDefault;
    NSUInteger beamSize = kServeDefaultBeamSize;
    std::string language;
    std::string hotwords;
    bool vadFilter = false;
    std::string vadModelPath;
    std::string liveModel;                 // "": the main model does live text too
    bool verbose = false;
};

/// What the request handlers need. Set up once in MWRunServe, then only
/// read. The transcriber and VAD are used only on gModelQueue.
struct ServerState {
    MWTranscriber *transcriber = nil;      // retained
    MWTranscriber *liveTranscriber = nil;  // retained; nil: no --live-model
    MWVoiceActivityDetector *vad = nil;    // retained; nil: energy fallback
    NSDictionary *baseOptions = nil;       // retained
    std::string modelName;
    std::string liveModelName;
    std::string defaultLanguage;
    std::string socketPath;                // "" for TCP
    bool verbose = false;
};

ServerState gState;

dispatch_queue_t gModelQueue = nullptr;
dispatch_queue_t gStateQueue = nullptr;

/// Open stream sessions by id. Only touched on gStateQueue.
std::map<std::string, std::shared_ptr<StreamSession>> gStreams;

/// The socket path, as a C string the signal handler can use.
char gSocketPathForSignal[sizeof(((struct sockaddr_un *)nullptr)->sun_path)] = {0};

void printServeUsage(FILE *out) {
    fprintf(out,
        "Usage: metalwhisper serve --model <path|alias> [OPTIONS]\n"
        "\n"
        "Serves POST /v1/audio/transcriptions (OpenAI-compatible: a multipart form\n"
        "with `file`, optional `prompt`, `language`, `response_format` json|text)\n"
        "with the model kept loaded. GET /health answers when it is ready.\n"
        "\n"
        "Live transcription: POST /v1/audio/streams opens a session; POST 16 kHz\n"
        "mono PCM16 (little-endian) to /v1/audio/streams/<id>/audio as you record\n"
        "and each answer carries {text, committed, partial}; POST .../end returns\n"
        "the final text. Pauses are found with Silero VAD when its model is found.\n"
        "\n"
        "Options:\n"
        "  --model <path|alias>     Model path, alias, or HF repo ID (required)\n"
        "  --live-model <path|alias>  A smaller, faster model (e.g. small.en) for\n"
        "                           live streams' text while you talk; --model\n"
        "                           then transcribes the whole recording at the end\n"
        "  --listen <addr>          A Unix socket path (e.g. ~/.whisper/stt.sock),\n"
        "                           host:port, or a port on 127.0.0.1\n"
        "                           (default: %s)\n"
        "  --compute-type <type>    auto, float32, float16, int8, int8_float16,\n"
        "                           int8_float32 (default: auto)\n"
        "  --beam-size <n>          Beam size (default: %lu, greedy, for latency)\n"
        "  --language <code>        Default language when a request names none\n"
        "                           (default: auto-detect)\n"
        "  --hotwords <text>        Words to bias every transcription toward\n"
        "  --vad-filter             Skip silence with Silero VAD\n"
        "  --vad-model <path>       Silero VAD ONNX model (auto-resolved)\n"
        "  --verbose                Log each request to stderr\n"
        "  --help                   Show this help\n"
        "\n"
        "webm/opus uploads (Chrome and Firefox recordings) need ffmpeg on PATH.\n",
        kDefaultListen, (unsigned long)kServeDefaultBeamSize);
}

bool parseServeArgs(int argc, const char *argv[], ServeOptions &opts) {
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        auto value = [&](const char *flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            printServeUsage(stdout);
            exit(0);
        } else if (strcmp(arg, "--model") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            opts.model = v;
        } else if (strcmp(arg, "--live-model") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            opts.liveModel = v;
        } else if (strcmp(arg, "--listen") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            opts.listen = v;
        } else if (strcmp(arg, "--compute-type") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            opts.computeType = MWCLIParseComputeType(v);
        } else if (strcmp(arg, "--beam-size") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            char *end = nullptr;
            long n = strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 1 || n > kMaxBeamSize) {
                fprintf(stderr, "Error: --beam-size must be a number from 1 to %ld\n", kMaxBeamSize);
                return false;
            }
            opts.beamSize = (NSUInteger)n;
        } else if (strcmp(arg, "--language") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            if (!isLanguageCode(v)) {
                fprintf(stderr, "Error: --language must be a language code such as en\n");
                return false;
            }
            opts.language = v;
        } else if (strcmp(arg, "--hotwords") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            opts.hotwords = v;
        } else if (strcmp(arg, "--vad-filter") == 0) {
            opts.vadFilter = true;
        } else if (strcmp(arg, "--vad-model") == 0) {
            const char *v = value(arg);
            if (!v) return false;
            opts.vadModelPath = v;
        } else if (strcmp(arg, "--verbose") == 0) {
            opts.verbose = true;
        } else {
            fprintf(stderr, "Error: Unknown option for serve: %s\n\n", arg);
            printServeUsage(stderr);
            return false;
        }
    }
    if (opts.model.empty()) {
        fprintf(stderr, "Error: --model is required\n\n");
        printServeUsage(stderr);
        return false;
    }
    return true;
}

NSString *ns(const std::string &s) {
    return [[[NSString alloc] initWithBytes:s.data()
                                     length:s.size()
                                   encoding:NSUTF8StringEncoding] autorelease];
}

std::string str(NSString *s) {
    const char *utf8 = [s UTF8String];
    return utf8 ? std::string(utf8) : std::string();
}

// ── Sockets ────────────────────────────────────────────────────────────────

bool sendAll(int fd, const std::string &data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = send(fd, data.data() + sent, data.size() - sent, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

/// Appends what the client sends next to `buffer`. Returns bytes read, 0 at
/// end of stream, -1 on error or timeout.
ssize_t recvSome(int fd, std::string &buffer) {
    char chunk[kReadChunkBytes];
    while (true) {
        ssize_t n = recv(fd, chunk, sizeof chunk, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n > 0) buffer.append(chunk, (size_t)n);
        return n;
    }
}

void setSocketTimeouts(int fd) {
    struct timeval tv;
    tv.tv_sec = kSocketTimeoutSeconds;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#ifdef SO_NOSIGPIPE
    int on = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
}

/// Creates the parent directory of a socket path if it is missing.
bool ensureParentDir(const std::string &path) {
    size_t slash = path.rfind('/');
    if (slash == std::string::npos || slash == 0) return true;
    NSString *dir = ns(path.substr(0, slash));
    NSError *err = nil;
    NSDictionary *attrs = @{NSFilePosixPermissions: @(kSocketDirMode)};
    if (![[NSFileManager defaultManager] createDirectoryAtPath:dir
                                   withIntermediateDirectories:YES
                                                    attributes:attrs
                                                         error:&err]) {
        fprintf(stderr, "Error: Cannot create %s: %s\n", [dir UTF8String],
                [[err localizedDescription] UTF8String]);
        return false;
    }
    return true;
}

/// Binds and listens on a Unix socket. A leftover socket nobody answers on
/// is replaced; a live one, or a path that isn't a socket, is an error.
int listenUnix(const std::string &path) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    if (path.size() >= sizeof addr.sun_path) {
        fprintf(stderr, "Error: Socket path is too long (max %zu bytes): %s\n",
                sizeof addr.sun_path - 1, path.c_str());
        return -1;
    }
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    if (!ensureParentDir(path)) return -1;

    struct stat st;
    if (lstat(path.c_str(), &st) == 0) {
        if (!S_ISSOCK(st.st_mode)) {
            fprintf(stderr, "Error: %s exists and is not a socket\n", path.c_str());
            return -1;
        }
        int probe = socket(AF_UNIX, SOCK_STREAM, 0);
        bool live = probe >= 0 && connect(probe, (struct sockaddr *)&addr, sizeof addr) == 0;
        if (probe >= 0) close(probe);
        if (live) {
            fprintf(stderr, "Error: Something is already serving on %s\n", path.c_str());
            return -1;
        }
        unlink(path.c_str());
    }

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        fprintf(stderr, "Error: socket(): %s\n", strerror(errno));
        return -1;
    }
    // Create the socket owner-only from the start, not just after chmod.
    mode_t oldMask = umask(0777 & ~kSocketMode);
    int bound = bind(fd, (struct sockaddr *)&addr, sizeof addr);
    umask(oldMask);
    if (bound != 0 || listen(fd, kListenBacklog) != 0) {
        fprintf(stderr, "Error: Cannot listen on %s: %s\n", path.c_str(), strerror(errno));
        close(fd);
        return -1;
    }
    chmod(path.c_str(), kSocketMode);
    return fd;
}

int listenTCP(const std::string &host, int port) {
    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo *res = nullptr;
    std::string portText = std::to_string(port);
    int gai = getaddrinfo(host.c_str(), portText.c_str(), &hints, &res);
    if (gai != 0) {
        fprintf(stderr, "Error: Cannot resolve %s: %s\n", host.c_str(), gai_strerror(gai));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int on = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, kListenBacklog) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        fprintf(stderr, "Error: Cannot listen on %s:%d: %s\n", host.c_str(), port, strerror(errno));
    }
    return fd;
}

// ── Requests ───────────────────────────────────────────────────────────────

/// 16 kHz mono float32 samples from an uploaded recording. Writes it to a
/// temp file named with the upload's extension, since AVFoundation (and its
/// ffmpeg fallback for webm) choose a decoder partly by extension.
NSData *decodeUpload(const FormPart &file, std::string &errorMessage) {
    NSString *name = [NSString stringWithFormat:@"mw_serve_%@.%@",
                      [[NSUUID UUID] UUIDString], ns(safeExtension(file.filename))];
    NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:name];
    NSData *bytes = [NSData dataWithBytesNoCopy:(void *)file.body.data()
                                         length:file.body.size()
                                   freeWhenDone:NO];
    if (![bytes writeToFile:path atomically:NO]) {
        errorMessage = "Couldn't write the recording to a temporary file";
        return nil;
    }
    NSError *err = nil;
    NSData *samples = [MWAudioDecoder decodeAudioAtURL:[NSURL fileURLWithPath:path] error:&err];
    [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
    if (!samples) {
        errorMessage = "Couldn't decode the audio: " + str([err localizedDescription]);
    }
    return samples;
}

/// Transcribes 16 kHz mono float32 `samples` with `model` (gState.transcriber
/// or gState.liveTranscriber). Call only on gModelQueue. Returns "" and sets
/// `text` on success, or an error message.
std::string decodeText(MWTranscriber *model, NSData *samples, const std::string &language,
                       const std::string &prompt, bool useVadFilter, std::string &text) {
    NSMutableDictionary *options = [gState.baseOptions mutableCopy];
    if (!prompt.empty()) options[@"initialPrompt"] = ns(prompt);
    // Stream steps are already cut at pauses; don't run the VAD filter again.
    if (!useVadFilter) [options removeObjectForKey:@"vadModelPath"];

    NSError *err = nil;
    NSArray<MWTranscriptionSegment *> *segments = nil;
    std::string failure;
    @try {
        segments = [model transcribeAudio:samples
                                              language:language.empty() ? nil : ns(language)
                                                  task:@"transcribe"
                                               options:options
                                        segmentHandler:nil
                                                  info:nullptr
                                                 error:&err];
    } @catch (NSException *e) {
        failure = "Transcription failed: " + str([e reason]);
    } @finally {
        // Also runs when a C++ exception passes through (unified exception
        // model on 64-bit); callers catch those.
        [options release];
    }
    if (!failure.empty()) return failure;
    if (!segments) return "Transcription failed: " + str([err localizedDescription]);

    std::string joined;
    for (MWTranscriptionSegment *seg in segments) {
        joined += str(seg.text);
        joined += ' ';
    }
    text = tidyTranscript(joined);
    return "";
}

/// Runs `work` on gModelQueue and waits, turning a C++ exception into an
/// error message instead of letting it cross GCD.
std::string onModelQueue(std::string (^work)(void)) {
    __block std::string failure;
    dispatch_sync(gModelQueue, ^{
        @autoreleasepool {
            try {
                failure = work();
            } catch (const std::exception &e) {
                failure = std::string("Internal error: ") + e.what();
            } catch (...) {
                failure = "Internal error";
            }
        }
    });
    return failure;
}

/// Answers POST /v1/audio/transcriptions.
std::string transcribe(const RequestHead &head, const std::string &body) {
    auto ct = head.headers.find("content-type");
    std::string boundary = multipartBoundary(ct == head.headers.end() ? "" : ct->second);
    if (boundary.empty()) return errorResponse(415, "Expected a multipart/form-data body");

    std::vector<FormPart> parts;
    if (!parseMultipart(body, boundary, parts)) return errorResponse(400, "Malformed multipart body");

    const FormPart *file = findPart(parts, "file");
    if (!file || file->body.empty()) return errorResponse(400, "No audio in the 'file' field");

    const FormPart *formatPart = findPart(parts, "response_format");
    std::string format = formatPart ? formatPart->body : "json";
    if (format != "json" && format != "text")
        return errorResponse(400, "response_format must be json or text");

    std::string language = gState.defaultLanguage;
    if (const FormPart *lang = findPart(parts, "language")) {
        if (!lang->body.empty()) {
            if (!isLanguageCode(lang->body))
                return errorResponse(400, "language must be a code such as en");
            language = lang->body;
        }
    }

    std::string decodeError;
    NSData *samples = decodeUpload(*file, decodeError);
    if (!samples) return errorResponse(415, decodeError);
    if (samples.length < sizeof(float)) return errorResponse(422, "The recording has no audio samples");

    std::string prompt;
    if (const FormPart *p = findPart(parts, "prompt")) prompt = truncateUtf8(p->body, kMaxPromptBytes);

    __block std::string text;
    std::string failure = onModelQueue(^std::string {
        return decodeText(gState.transcriber, samples, language, prompt, true, text);
    });
    if (!failure.empty()) return errorResponse(500, failure);
    if (format == "text") return httpResponse(200, "text/plain; charset=utf-8", text);
    return httpResponse(200, "application/json", "{\"text\":" + jsonString(text) + "}");
}

// ── Live transcription streams ─────────────────────────────────────────────

double monotonicSeconds() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

std::string newStreamId() {
    unsigned char bytes[kStreamIdBytes];
    arc4random_buf(bytes, sizeof bytes);
    static const char kHex[] = "0123456789abcdef";
    std::string id;
    for (unsigned char b : bytes) {
        id += kHex[b >> 4];
        id += kHex[b & 0xf];
    }
    return id;
}

/// Per-window speech probabilities: Silero if loaded, else the energy
/// fallback. Call only on gModelQueue.
std::vector<float> speechProbabilities(const std::vector<float> &audio) {
    if (gState.vad && !audio.empty()) {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)audio.data()
                                            length:audio.size() * sizeof(float)
                                      freeWhenDone:NO];
        NSError *err = nil;
        NSArray<NSNumber *> *probs = [gState.vad speechProbabilities:data error:&err];
        if (probs) {
            std::vector<float> out;
            out.reserve([probs count]);
            for (NSNumber *n in probs) out.push_back([n floatValue]);
            return out;
        }
        if (gState.verbose) {
            fprintf(stderr, "VAD failed (%s); using the energy fallback\n",
                    [[err localizedDescription] UTF8String]);
        }
    }
    return energySpeechProbabilities(audio.data(), audio.size());
}

void scheduleStep(std::shared_ptr<StreamSession> session);

/// The process's memory footprint in MB as Activity Monitor counts it,
/// GPU buffers included (RSS leaves those out). -1 if unknown.
long footprintMB() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return -1;
    return (long)(info.phys_footprint / (1024 * 1024));
}

/// --verbose: the footprint at a point in start-up or after a step.
void logMemory(const char *when) {
    if (gState.verbose) fprintf(stderr, "memory: %ld MB %s\n", footprintMB(), when);
}

/// One stderr line per stream step (--verbose): what it decided, on how much
/// audio, how much of it the VAD called speech, how long each part took and
/// what it heard. For finding out why live text is slow or missing.
void logStep(const StepPlan &plan, const std::vector<float> &probs, size_t samples, bool final,
             double vadSeconds, double decodeSeconds, const std::string &text) {
    static const char *const kKinds[] = {"idle", "partial", "commit", "drop"};
    const size_t kind = (size_t)plan.kind;
    size_t speech = 0;
    for (float p : probs) speech += p >= kSpeechThreshold ? 1 : 0;
    fprintf(stderr, "stream step%s: %s, %.2fs audio, %zu/%zu windows speech (%s), vad %.0f ms, decode %.0f ms, %ld MB: \"%s\"\n",
            final ? " (end)" : "", kind < sizeof kKinds / sizeof *kKinds ? kKinds[kind] : "?",
            (double)samples / kStreamSampleRate, speech, probs.size(), gState.vad ? "silero" : "energy",
            vadSeconds * 1000, decodeSeconds * 1000, footprintMB(), text.c_str());
}

/// One step for `session`: plan on a snapshot of its audio, transcribe if the
/// plan says so, apply. Call only on gModelQueue. `final` commits everything.
std::string runStep(const std::shared_ptr<StreamSession> &session, bool final) {
    __block std::vector<float> audio;
    __block std::string language;
    __block std::string prompt;
    dispatch_sync(gStateQueue, ^{
        audio = session->audio();
        session->markStepped(audio.size());
        language = session->language();
        prompt = session->decodePrompt();
    });

    const double started = monotonicSeconds();
    std::vector<float> probs = speechProbabilities(audio);
    StepPlan plan = planStep(probs, audio.size(), final);
    const double planned = monotonicSeconds();
    std::string text;
    std::string failure;
    if (plan.kind == StepKind::Partial || plan.kind == StepKind::Commit) {
        NSData *slice = [NSData dataWithBytesNoCopy:(void *)(audio.data() + plan.begin)
                                             length:(plan.end - plan.begin) * sizeof(float)
                                       freeWhenDone:NO];
        // The live model, if there is one, writes the text as you talk.
        MWTranscriber *model = gState.liveTranscriber ? gState.liveTranscriber : gState.transcriber;
        failure = decodeText(model, slice, language, prompt, false, text);
        // A failed partial just keeps the old one; a failed commit still
        // drops its audio so the stream doesn't retry it forever.
        if (!failure.empty() && plan.kind == StepKind::Partial) plan.kind = StepKind::Idle;
    }
    if (gState.verbose) logStep(plan, probs, audio.size(), final, planned - started,
                                monotonicSeconds() - planned, text);

    __block StepPlan applied = plan;
    __block std::string appliedText = text;
    dispatch_sync(gStateQueue, ^{
        session->apply(applied, appliedText);
        session->busy = false;
        if (!final) scheduleStep(session);
    });
    return failure;
}

/// Queues a step if enough new audio arrived and none is queued. Call only
/// on gStateQueue.
void scheduleStep(std::shared_ptr<StreamSession> session) {
    if (session->busy || session->ending || !session->wantsStep()) return;
    session->busy = true;
    dispatch_async(gModelQueue, ^{
        @autoreleasepool {
            try {
                std::string failure = runStep(session, false);
                if (!failure.empty() && gState.verbose) fprintf(stderr, "stream step: %s\n", failure.c_str());
            } catch (...) {
                dispatch_sync(gStateQueue, ^{ session->busy = false; });
                if (gState.verbose) fprintf(stderr, "stream step: internal error\n");
            }
        }
    });
}

/// Looks up a stream on gStateQueue and runs `body` there with it (nullptr
/// if there is none). Returns body's response.
std::string withStream(const std::string &id,
                       std::string (^body)(const std::shared_ptr<StreamSession> &)) {
    __block std::string response;
    dispatch_sync(gStateQueue, ^{
        auto it = gStreams.find(id);
        std::shared_ptr<StreamSession> session = it == gStreams.end() ? nullptr : it->second;
        if (session) session->lastSeen = monotonicSeconds();
        response = body(session);
    });
    return response;
}

std::string openStream(const RequestHead &head, const std::string &body) {
    std::string language = gState.defaultLanguage;
    std::string prompt;
    if (!body.empty()) {
        auto ct = head.headers.find("content-type");
        std::string boundary = multipartBoundary(ct == head.headers.end() ? "" : ct->second);
        if (boundary.empty()) return errorResponse(415, "Expected an empty or multipart/form-data body");
        std::vector<FormPart> parts;
        if (!parseMultipart(body, boundary, parts)) return errorResponse(400, "Malformed multipart body");
        if (const FormPart *lang = findPart(parts, "language")) {
            if (!lang->body.empty()) {
                if (!isLanguageCode(lang->body)) return errorResponse(400, "language must be a code such as en");
                language = lang->body;
            }
        }
        if (const FormPart *p = findPart(parts, "prompt")) prompt = p->body;
    }

    __block std::string response;
    dispatch_sync(gStateQueue, ^{
        if (gStreams.size() >= kMaxStreams) {
            response = errorResponse(429, "Too many live transcriptions open");
            return;
        }
        std::string id = newStreamId();
        auto session = std::make_shared<StreamSession>(language, prompt);
        // Kept for the main model's pass over the whole recording at the end.
        if (gState.liveTranscriber) session->keepRecording();
        session->lastSeen = monotonicSeconds();
        gStreams[id] = session;
        response = httpResponse(201, "application/json", session->stateJson(id, false));
    });
    return response;
}

std::string appendStream(const std::string &id, const std::string &body) {
    return withStream(id, ^std::string(const std::shared_ptr<StreamSession> &session) {
        if (!session) return errorResponse(404, "No such stream");
        if (session->ending) return errorResponse(409, "The stream is ending");
        if (!session->appendPcm16(body))
            return errorResponse(429, "Transcription is falling behind; slow down or end the stream");
        scheduleStep(session);
        return httpResponse(200, "application/json", session->stateJson(id, false));
    });
}

/// With --live-model: transcribes the stream's whole recording with the main
/// model and makes that the final text. Returns false (changing nothing) if
/// there is no whole recording or the pass fails, so the caller finishes
/// with the live model's text instead. Call only on gModelQueue.
bool finalPass(const std::shared_ptr<StreamSession> &session) {
    __block bool have = false;
    __block std::vector<float> recording;
    __block std::string language;
    __block std::string prompt;
    dispatch_sync(gStateQueue, ^{
        have = session->hasRecording();
        if (!have) return;
        recording = session->recording();
        language = session->language();
        prompt = session->prompt();
    });
    if (!have) {
        if (gState.verbose) fprintf(stderr, "stream final pass: no whole recording; keeping the live text\n");
        return false;
    }

    NSData *samples = [NSData dataWithBytesNoCopy:recording.data()
                                           length:recording.size() * sizeof(float)
                                     freeWhenDone:NO];
    const double started = monotonicSeconds();
    std::string text;
    std::string failure = decodeText(gState.transcriber, samples, language, prompt, true, text);
    if (gState.verbose) {
        if (failure.empty()) {
            fprintf(stderr, "stream final pass: %.2fs audio, %.0f ms, %ld MB: \"%s\"\n",
                    (double)recording.size() / kStreamSampleRate, (monotonicSeconds() - started) * 1000,
                    footprintMB(), text.c_str());
        } else {
            fprintf(stderr, "stream final pass failed (%s); keeping the live text\n", failure.c_str());
        }
    }
    if (!failure.empty()) return false;

    __block std::string finalText = text;
    dispatch_sync(gStateQueue, ^{
        session->finish(finalText);
    });
    return true;
}

std::string endStream(const std::string &id) {
    __block std::shared_ptr<StreamSession> session;
    std::string refused = withStream(id, ^std::string(const std::shared_ptr<StreamSession> &found) {
        if (!found) return errorResponse(404, "No such stream");
        if (found->ending) return errorResponse(409, "The stream is already ending");
        found->ending = true;
        session = found;
        return "";
    });
    if (!refused.empty()) return refused;

    // Runs after any step already queued for this session.
    std::string failure = onModelQueue(^std::string {
        if (gState.liveTranscriber && finalPass(session)) return std::string();
        return runStep(session, true);
    });

    __block std::string state;
    dispatch_sync(gStateQueue, ^{
        gStreams.erase(id);
        state = session->stateJson(id, true);
    });
    if (!failure.empty()) return errorResponse(500, failure);
    return httpResponse(200, "application/json", state);
}

std::string streamRoute(StreamRoute route, const std::string &id, const RequestHead &head,
                        const std::string &body) {
    switch (route) {
        case StreamRoute::Collection:
            if (head.method != "POST") return errorResponse(405, "Use POST");
            return openStream(head, body);
        case StreamRoute::Audio:
            if (head.method != "POST") return errorResponse(405, "Use POST");
            return appendStream(id, body);
        case StreamRoute::End:
            if (head.method != "POST") return errorResponse(405, "Use POST");
            return endStream(id);
        case StreamRoute::Session:
            if (head.method == "GET") {
                return withStream(id, ^std::string(const std::shared_ptr<StreamSession> &session) {
                    if (!session) return errorResponse(404, "No such stream");
                    return httpResponse(200, "application/json", session->stateJson(id, false));
                });
            }
            if (head.method == "DELETE") {
                return withStream(id, ^std::string(const std::shared_ptr<StreamSession> &session) {
                    if (!session) return errorResponse(404, "No such stream");
                    session->ending = true;  // a queued step finishes on its own copy
                    gStreams.erase(id);
                    return httpResponse(200, "application/json", "{\"deleted\":true}");
                });
            }
            return errorResponse(405, "Use GET or DELETE");
        case StreamRoute::None:
            break;
    }
    return errorResponse(404, "Not found");
}

/// Drops streams whose client stopped talking to us. Runs on gStateQueue.
void sweepIdleStreams() {
    double now = monotonicSeconds();
    for (auto it = gStreams.begin(); it != gStreams.end();) {
        const auto &session = it->second;
        if (!session->busy && !session->ending && now - session->lastSeen > kStreamIdleSeconds) {
            if (gState.verbose) fprintf(stderr, "stream %s expired\n", it->first.c_str());
            it = gStreams.erase(it);
        } else {
            ++it;
        }
    }
}

std::string route(const RequestHead &head, const std::string &body) {
    if (head.path == "/" || head.path == "/health") {
        if (head.method != "GET") return errorResponse(405, "Use GET");
        return httpResponse(200, "application/json",
                            "{\"status\":\"ok\",\"model\":" + jsonString(gState.modelName) +
                                ",\"streaming\":true,\"sample_rate\":" + std::to_string(kStreamSampleRate) +
                                ",\"vad\":" + jsonString(gState.vad ? "silero" : "energy") +
                                (gState.liveTranscriber ? ",\"live_model\":" + jsonString(gState.liveModelName) : "") +
                                "}");
    }
    std::string streamId;
    StreamRoute stream = parseStreamPath(head.path, streamId);
    if (stream != StreamRoute::None) return streamRoute(stream, streamId, head, body);
    if (head.path == "/v1/audio/transcriptions") {
        if (head.method != "POST") return errorResponse(405, "Use POST");
        return transcribe(head, body);
    }
    return errorResponse(404, "Not found");
}

/// Reads one request from `fd`, answers it and returns the status sent
/// (0 if the client went away before sending a whole request).
int serveConnection(int fd, std::string &methodPath) {
    std::string buffer;
    RequestHead head;
    size_t headEnd = 0;
    while (true) {
        HeadResult r = parseRequestHead(buffer, head, headEnd);
        if (r == HeadResult::Ok) break;
        if (r == HeadResult::Bad) {
            sendAll(fd, errorResponse(400, "Malformed request"));
            return 400;
        }
        if (r == HeadResult::TooLarge) {
            sendAll(fd, errorResponse(431, "Request head too large"));
            return 431;
        }
        ssize_t n = recvSome(fd, buffer);
        if (n == 0) return 0;
        if (n < 0) {
            if (buffer.empty()) return 0;
            sendAll(fd, errorResponse(408, "Timed out reading the request"));
            return 408;
        }
    }
    methodPath = head.method + " " + head.path;

    size_t bodyLength = 0;
    if (head.method == "POST") {
        if (head.chunked || !head.hasContentLength) {
            sendAll(fd, errorResponse(411, "Send Content-Length (chunked bodies are not supported)"));
            return 411;
        }
        if (head.contentLength > kMaxBodyBytes) {
            sendAll(fd, errorResponse(413, "The recording is too large (25 MB max)"));
            return 413;
        }
        bodyLength = head.contentLength;
    }
    while (buffer.size() - headEnd < bodyLength) {
        ssize_t n = recvSome(fd, buffer);
        if (n == 0) return 0;
        if (n < 0) {
            sendAll(fd, errorResponse(408, "Timed out reading the request body"));
            return 408;
        }
    }

    std::string response;
    try {
        response = route(head, buffer.substr(headEnd, bodyLength));
    } catch (const std::exception &e) {
        response = errorResponse(500, std::string("Internal error: ") + e.what());
    } catch (...) {
        response = errorResponse(500, "Internal error");
    }
    sendAll(fd, response);
    // The status code is the second token of the status line.
    return atoi(response.c_str() + strlen("HTTP/1.1 "));
}

void acceptConnections(int listenFd, dispatch_semaphore_t slots) {
    dispatch_queue_t workers = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    while (true) {
        int fd = accept(listenFd, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR) continue;
            return;  // EAGAIN: no more pending; anything else: try again next event.
        }
        // macOS sockets inherit O_NONBLOCK from the listener; requests are
        // read with blocking calls bounded by the socket timeouts.
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
        setSocketTimeouts(fd);

        // Wait for a free slot (the accept queue stalls; clients queue in
        // the listen backlog), then serve the connection on a worker.
        dispatch_semaphore_wait(slots, DISPATCH_TIME_FOREVER);
        dispatch_async(workers, ^{
            @autoreleasepool {
                NSDate *started = [NSDate date];
                std::string methodPath = "-";
                int status = serveConnection(fd, methodPath);
                if (gState.verbose && status != 0) {
                    fprintf(stderr, "%s %d %.2fs\n", methodPath.c_str(), status,
                            -[started timeIntervalSinceNow]);
                }
            }
            close(fd);
            dispatch_semaphore_signal(slots);
        });
    }
}

void removeSocketAndExit(int sig) {
    if (gSocketPathForSignal[0] != '\0') unlink(gSocketPathForSignal);
    _exit(sig == SIGTERM || sig == SIGINT ? 0 : 128 + sig);
}

/// Decodes a second of silence with `model`: the first transcription is much
/// slower than the rest (Metal pipelines are built on first use), so pay
/// that before listening rather than on the first dictation.
void warmUp(MWTranscriber *model, const char *name, const std::string &language) {
    if (gState.verbose) fprintf(stderr, "Warming up %s...\n", name);
    @autoreleasepool {
        std::vector<float> silence(kStreamSampleRate, 0.0f);  // one second
        NSData *warmup = [NSData dataWithBytesNoCopy:silence.data()
                                              length:silence.size() * sizeof(float)
                                        freeWhenDone:NO];
        std::string ignored;
        try {
            std::string failure = decodeText(model, warmup, language, "", false, ignored);
            if (!failure.empty()) fprintf(stderr, "Warning: Warm-up of %s failed: %s\n", name, failure.c_str());
        } catch (const std::exception &e) {
            fprintf(stderr, "Warning: Warm-up of %s failed: %s\n", name, e.what());
        } catch (...) {
            fprintf(stderr, "Warning: Warm-up of %s failed\n", name);
        }
    }
}

}  // namespace

int MWRunServe(int argc, const char *argv[]) {
    ServeOptions opts;
    if (!parseServeArgs(argc, argv, opts)) return 1;

    ListenAddress address;
    if (!parseListenAddress(opts.listen, str(NSHomeDirectory()), address)) {
        fprintf(stderr, "Error: --listen must be a socket path, host:port or a port, not %s\n",
                opts.listen.c_str());
        return 1;
    }

    // Live streams use the VAD to find pauses whether or not --vad-filter is on.
    if (opts.vadModelPath.empty()) {
        NSString *found = MWCLIFindVadModel();
        if (found) opts.vadModelPath = str(found);
    }
    if (opts.vadFilter && opts.vadModelPath.empty()) {
        fprintf(stderr, "Warning: --vad-filter specified but silero_vad_v6.onnx not found; "
                        "VAD is off.\n");
        opts.vadFilter = false;
    }

    // Load the model before listening, so the socket exists only once
    // requests can be served.
    NSError *error = nil;
    NSString *modelPath = MWCLIResolveModel(ns(opts.model), opts.verbose, &error);
    if (!modelPath) {
        fprintf(stderr, "Error: %s\n", [[error localizedDescription] UTF8String]);
        return 1;
    }
    if (opts.verbose) {
        fprintf(stderr, "memory: %ld MB before loading the model\n", footprintMB());
        fprintf(stderr, "Loading model from %s...\n", [modelPath UTF8String]);
    }
    MWTranscriber *transcriber = [[MWTranscriber alloc] initWithModelPath:modelPath
                                                              computeType:opts.computeType
                                                                    error:&error];
    if (!transcriber) {
        fprintf(stderr, "Error: Failed to load model: %s\n", [[error localizedDescription] UTF8String]);
        return 1;
    }

    if (opts.verbose) fprintf(stderr, "memory: %ld MB after loading the model\n", footprintMB());

    MWTranscriber *liveTranscriber = nil;
    if (!opts.liveModel.empty()) {
        NSString *livePath = MWCLIResolveModel(ns(opts.liveModel), opts.verbose, &error);
        if (livePath) {
            if (opts.verbose) fprintf(stderr, "Loading live model from %s...\n", [livePath UTF8String]);
            liveTranscriber = [[MWTranscriber alloc] initWithModelPath:livePath
                                                           computeType:opts.computeType
                                                                 error:&error];
        }
        if (!liveTranscriber) {
            fprintf(stderr, "Error: Failed to load the live model: %s\n",
                    [[error localizedDescription] UTF8String]);
            [transcriber release];
            return 1;
        }
        if (opts.verbose) fprintf(stderr, "memory: %ld MB after loading the live model\n", footprintMB());
    }

    MWVoiceActivityDetector *vad = nil;
    if (!opts.vadModelPath.empty()) {
        NSError *vadError = nil;
        vad = [[MWVoiceActivityDetector alloc] initWithModelPath:ns(opts.vadModelPath) error:&vadError];
        if (!vad) {
            fprintf(stderr, "Warning: Couldn't load the VAD model (%s); live streams find pauses "
                            "by loudness instead.\n", [[vadError localizedDescription] UTF8String]);
        }
    } else {
        fprintf(stderr, "Note: silero_vad_v6.onnx not found; live streams find pauses by loudness. "
                        "Pass --vad-model to use Silero VAD.\n");
    }

    NSMutableDictionary *base = [[NSMutableDictionary alloc] init];
    base[@"beamSize"] = @(opts.beamSize);
    // One short recording per request: nothing earlier to condition on.
    base[@"conditionOnPreviousText"] = @NO;
    if (!opts.hotwords.empty()) base[@"hotwords"] = ns(opts.hotwords);
    if (opts.vadFilter) base[@"vadModelPath"] = ns(opts.vadModelPath);

    gState.transcriber = transcriber;  // owns the +1 from alloc
    gState.liveTranscriber = liveTranscriber;  // owns the +1 from alloc (or nil)
    gState.liveModelName = opts.liveModel;
    gState.vad = vad;                  // owns the +1 from alloc (or nil)
    gState.baseOptions = base;         // owns the +1 from alloc
    gState.modelName = opts.model;
    gState.defaultLanguage = opts.language;
    gState.verbose = opts.verbose;
    // The library's own diagnostics (e.g. a failed generate, which otherwise
    // just yields no text) go to stderr too.
    if (opts.verbose) MWDebugLoggingEnabled = YES;

    warmUp(transcriber, "the model", opts.language);
    if (liveTranscriber) warmUp(liveTranscriber, "the live model", opts.language);
    // The warm-up's working buffers stay in the Metal allocator's cache
    // otherwise; steps take what they need again.
    logMemory("after the warm-up");
    [transcriber releaseCachedMemory];
    logMemory("after releasing cached GPU buffers");

    int listenFd = address.isUnix ? listenUnix(address.path) : listenTCP(address.host, address.port);
    if (listenFd < 0) {
        [transcriber release];
        [liveTranscriber release];
        gState.liveTranscriber = nil;
        [vad release];
        [base release];
        gState.transcriber = nil;
        gState.vad = nil;
        gState.baseOptions = nil;
        return 1;
    }
    fcntl(listenFd, F_SETFL, fcntl(listenFd, F_GETFL, 0) | O_NONBLOCK);

    if (address.isUnix) {
        gState.socketPath = address.path;
        strlcpy(gSocketPathForSignal, address.path.c_str(), sizeof gSocketPathForSignal);
    }

    // A client hanging up mid-response must not kill the server.
    signal(SIGPIPE, SIG_IGN);
    // Clean up the socket on Ctrl-C, launchctl stop, or kill.
    signal(SIGINT, removeSocketAndExit);
    signal(SIGTERM, removeSocketAndExit);
    signal(SIGHUP, removeSocketAndExit);

    gModelQueue = dispatch_queue_create("mw.serve.model", DISPATCH_QUEUE_SERIAL);
    gStateQueue = dispatch_queue_create("mw.serve.streams", DISPATCH_QUEUE_SERIAL);

    dispatch_source_t sweep = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, gStateQueue);
    dispatch_source_set_timer(sweep, dispatch_time(DISPATCH_TIME_NOW, kStreamSweepSeconds * NSEC_PER_SEC),
                              kStreamSweepSeconds * NSEC_PER_SEC, NSEC_PER_SEC);
    dispatch_source_set_event_handler(sweep, ^{
        sweepIdleStreams();
    });
    dispatch_resume(sweep);

    dispatch_semaphore_t slots = dispatch_semaphore_create(kMaxConnections);
    dispatch_queue_t acceptQueue = dispatch_queue_create("mw.serve.accept", DISPATCH_QUEUE_SERIAL);
    dispatch_source_t source =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)listenFd, 0, acceptQueue);
    dispatch_source_set_event_handler(source, ^{
        acceptConnections(listenFd, slots);
    });
    dispatch_resume(source);

    if (address.isUnix) {
        fprintf(stderr, "metalwhisper serve: %s ready on %s\n", opts.model.c_str(), address.path.c_str());
    } else {
        fprintf(stderr, "metalwhisper serve: %s ready on http://%s:%d\n", opts.model.c_str(),
                address.host.c_str(), address.port);
    }
    dispatch_main();  // Never returns; signals end the process.
}
