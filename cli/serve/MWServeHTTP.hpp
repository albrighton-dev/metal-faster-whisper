// cli/serve/MWServeHTTP.hpp — HTTP/1.1 and multipart parsing for `metalwhisper serve`.
//
// Plain C++17 with no Apple dependencies, so it is unit-tested on its own
// (tests/test_serve_http.cpp). The socket loop and the transcriber glue
// live in cli/mw_serve.mm.

#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace mwserve {

/// Largest request head (request line + headers) we accept, in bytes.
/// 16 KiB matches common server defaults (nginx large_client_header_buffers).
constexpr size_t kMaxHeadBytes = 16 * 1024;

/// Largest request body we accept: 25 MiB, OpenAI's limit for
/// /v1/audio/transcriptions uploads, plus room for the multipart framing.
constexpr size_t kMaxBodyBytes = 25 * 1024 * 1024 + 64 * 1024;

/// Longest initial prompt we pass to the model, in bytes. Whisper reads at
/// most 224 prompt tokens (half its 448-token context); 1000 bytes covers it.
constexpr size_t kMaxPromptBytes = 1000;

/// A parsed request line and headers.
struct RequestHead {
    std::string method;
    /// The request target as sent, e.g. "/v1/audio/transcriptions?x=1".
    std::string target;
    /// The target without its query string.
    std::string path;
    /// Header names lowercased; a repeated header keeps its last value.
    std::map<std::string, std::string> headers;
    /// Content-Length, if sent and valid.
    bool hasContentLength = false;
    size_t contentLength = 0;
    /// Transfer-Encoding: chunked (which we refuse with 411).
    bool chunked = false;
};

enum class HeadResult {
    /// No blank line yet: read more.
    Incomplete,
    /// Parsed; `headEnd` is the offset of the body's first byte.
    Ok,
    /// Malformed: answer 400.
    Bad,
    /// No blank line within kMaxHeadBytes: answer 431.
    TooLarge,
};

/// Parses the request head at the start of `buffer`.
HeadResult parseRequestHead(const std::string &buffer, RequestHead &out, size_t &headEnd);

/// The `boundary` parameter of a multipart/form-data Content-Type, or "" if
/// the type isn't multipart/form-data or has no usable boundary.
std::string multipartBoundary(const std::string &contentType);

/// One part of a multipart/form-data body.
struct FormPart {
    std::string name;
    std::string filename;
    std::string contentType;
    std::string body;
};

/// Splits a multipart/form-data body. Returns false if it is malformed
/// (no opening boundary, a part without a blank line, no closing boundary).
bool parseMultipart(const std::string &body, const std::string &boundary,
                    std::vector<FormPart> &out);

/// The first part named `name`, or nullptr.
const FormPart *findPart(const std::vector<FormPart> &parts, const std::string &name);

/// `s` as a JSON string literal, quotes included.
std::string jsonString(const std::string &s);

/// A complete HTTP/1.1 response that closes the connection.
std::string httpResponse(int status, const std::string &contentType, const std::string &body);

/// `{"error":{"message":...}}` in OpenAI's shape, as a full response.
std::string errorResponse(int status, const std::string &message);

/// Where to listen: a Unix socket path, or a TCP host and port.
struct ListenAddress {
    bool isUnix = false;
    std::string path;
    std::string host;
    int port = 0;
};

/// Parses `--listen`: a socket path (contains '/', or starts with '~' or
/// '.'), `host:port`, or a bare port (on 127.0.0.1). `home` expands a
/// leading "~/". Returns false for anything else, or a port outside 1-65535.
bool parseListenAddress(const std::string &value, const std::string &home, ListenAddress &out);

/// Whitespace collapsed to single spaces and trimmed; Whisper's silence
/// markers ([BLANK_AUDIO] and the like) removed.
std::string tidyTranscript(const std::string &text);

/// At most `maxBytes` of `s`, cut back so no UTF-8 sequence is split.
std::string truncateUtf8(const std::string &s, size_t maxBytes);

/// The upload's file extension, lowercased, if it is 1-5 ASCII letters or
/// digits (so it is safe in a temp file name); otherwise "bin".
/// AVFoundation and ffmpeg pick the decoder partly by extension.
std::string safeExtension(const std::string &filename);

/// Whether `code` looks like a Whisper language code: 2-3 lowercase ASCII
/// letters ("en", "haw", "yue").
bool isLanguageCode(const std::string &code);

}  // namespace mwserve
