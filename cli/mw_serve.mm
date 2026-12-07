// cli/mw_serve.mm — `metalwhisper serve`: an OpenAI-compatible transcription server.
// Manual retain/release (-fno-objc-arc)
//
// Keeps one model loaded and answers POST /v1/audio/transcriptions (multipart
// form: file, plus optional prompt, language and response_format), the same
// shape as OpenAI's API, whisper.cpp's whisper-server and speaches. It listens
// on a Unix socket (to forward over SSH with `ssh -R`) or a TCP port.
//
// Requests are served one at a time on a serial queue: MWTranscriber is not
// safe for concurrent transcriptions (see MWTranscriber.h, Fix H2), and a
// dictation client sends one recording at a time anyway.
//
// HTTP and multipart parsing live in serve/MWServeHTTP.cpp (plain C++, tested
// by tests/test_serve_http.cpp).

#import <Foundation/Foundation.h>
#import "MWTranscriber.h"
#import "MWAudioDecoder.h"
#import "mw_cli_common.h"
#import "mw_serve.h"

#include "serve/MWServeHTTP.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <netdb.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

using namespace mwserve;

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

struct ServeOptions {
    std::string model;
    std::string listen = kDefaultListen;
    MWComputeType computeType = MWComputeTypeDefault;
    NSUInteger beamSize = kServeDefaultBeamSize;
    std::string language;
    std::string hotwords;
    bool vadFilter = false;
    std::string vadModelPath;
    bool verbose = false;
};

/// What the request handlers need. Set up once in MWRunServe, then only
/// read, on the serial request queue.
struct ServerState {
    MWTranscriber *transcriber = nil;      // retained
    NSDictionary *baseOptions = nil;       // retained
    std::string modelName;
    std::string defaultLanguage;
    std::string socketPath;                // "" for TCP
    bool verbose = false;
};

ServerState gState;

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
        "Options:\n"
        "  --model <path|alias>     Model path, alias, or HF repo ID (required)\n"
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

    NSMutableDictionary *options = [gState.baseOptions mutableCopy];
    if (const FormPart *prompt = findPart(parts, "prompt")) {
        std::string p = truncateUtf8(prompt->body, kMaxPromptBytes);
        if (!p.empty()) options[@"initialPrompt"] = ns(p);
    }

    NSError *err = nil;
    NSArray<MWTranscriptionSegment *> *segments = nil;
    std::string failure;
    @try {
        segments = [gState.transcriber transcribeAudio:samples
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
        // model on 64-bit); serveConnection catches those.
        [options release];
    }
    if (!failure.empty()) return errorResponse(500, failure);
    if (!segments) return errorResponse(500, "Transcription failed: " + str([err localizedDescription]));

    std::string text;
    for (MWTranscriptionSegment *seg in segments) {
        text += str(seg.text);
        text += ' ';
    }
    text = tidyTranscript(text);
    if (format == "text") return httpResponse(200, "text/plain; charset=utf-8", text);
    return httpResponse(200, "application/json", "{\"text\":" + jsonString(text) + "}");
}

std::string route(const RequestHead &head, const std::string &body) {
    if (head.path == "/" || head.path == "/health") {
        if (head.method != "GET") return errorResponse(405, "Use GET");
        return httpResponse(200, "application/json",
                            "{\"status\":\"ok\",\"model\":" + jsonString(gState.modelName) + "}");
    }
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

void acceptConnections(int listenFd) {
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
    }
}

void removeSocketAndExit(int sig) {
    if (gSocketPathForSignal[0] != '\0') unlink(gSocketPathForSignal);
    _exit(sig == SIGTERM || sig == SIGINT ? 0 : 128 + sig);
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

    if (opts.vadFilter && opts.vadModelPath.empty()) {
        NSString *found = MWCLIFindVadModel();
        if (found) {
            opts.vadModelPath = str(found);
        } else {
            fprintf(stderr, "Warning: --vad-filter specified but silero_vad_v6.onnx not found; "
                            "VAD is off.\n");
            opts.vadFilter = false;
        }
    }

    // Load the model before listening, so the socket exists only once
    // requests can be served.
    NSError *error = nil;
    NSString *modelPath = MWCLIResolveModel(ns(opts.model), opts.verbose, &error);
    if (!modelPath) {
        fprintf(stderr, "Error: %s\n", [[error localizedDescription] UTF8String]);
        return 1;
    }
    if (opts.verbose) fprintf(stderr, "Loading model from %s...\n", [modelPath UTF8String]);
    MWTranscriber *transcriber = [[MWTranscriber alloc] initWithModelPath:modelPath
                                                              computeType:opts.computeType
                                                                    error:&error];
    if (!transcriber) {
        fprintf(stderr, "Error: Failed to load model: %s\n", [[error localizedDescription] UTF8String]);
        return 1;
    }

    NSMutableDictionary *base = [[NSMutableDictionary alloc] init];
    base[@"beamSize"] = @(opts.beamSize);
    // One short recording per request: nothing earlier to condition on.
    base[@"conditionOnPreviousText"] = @NO;
    if (!opts.hotwords.empty()) base[@"hotwords"] = ns(opts.hotwords);
    if (opts.vadFilter) base[@"vadModelPath"] = ns(opts.vadModelPath);

    gState.transcriber = transcriber;  // owns the +1 from alloc
    gState.baseOptions = base;         // owns the +1 from alloc
    gState.modelName = opts.model;
    gState.defaultLanguage = opts.language;
    gState.verbose = opts.verbose;

    int listenFd = address.isUnix ? listenUnix(address.path) : listenTCP(address.host, address.port);
    if (listenFd < 0) {
        [transcriber release];
        [base release];
        gState.transcriber = nil;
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

    dispatch_queue_t queue = dispatch_queue_create("mw.serve.requests", DISPATCH_QUEUE_SERIAL);
    dispatch_source_t source =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)listenFd, 0, queue);
    dispatch_source_set_event_handler(source, ^{
        acceptConnections(listenFd);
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
