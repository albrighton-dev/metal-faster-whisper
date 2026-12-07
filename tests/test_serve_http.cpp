// tests/test_serve_http.cpp — Tier 1 tests for cli/serve/MWServeHTTP (no model, no GPU).
//
// Plain C++17, so it also builds off macOS:
//   c++ -std=c++17 -I cli/serve tests/test_serve_http.cpp cli/serve/MWServeHTTP.cpp

#include "MWServeHTTP.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace mwserve;

static int gPass = 0;
static int gFail = 0;

#define CHECK(name, cond) do { \
    if (cond) { std::printf("  PASS: %s\n", name); gPass++; } \
    else { std::printf("  FAIL: %s (%s:%d)\n", name, __FILE__, __LINE__); gFail++; } \
} while (0)

static std::string form(const std::string &boundary, const std::vector<std::string> &parts) {
    std::string body;
    for (const std::string &p : parts) body += "--" + boundary + "\r\n" + p + "\r\n";
    body += "--" + boundary + "--\r\n";
    return body;
}

// ── parseRequestHead ────────────────────────────────────────────────────────

static void test_head_post_with_length_parses() {
    RequestHead h; size_t end = 0;
    std::string req = "POST /v1/audio/transcriptions?x=1 HTTP/1.1\r\nHost: localhost\r\n"
                      "Content-Length: 12\r\nContent-Type: multipart/form-data; boundary=b\r\n\r\nbody";
    CHECK("test_head_post_with_length_parses",
          parseRequestHead(req, h, end) == HeadResult::Ok && h.method == "POST" &&
          h.path == "/v1/audio/transcriptions" && h.target == "/v1/audio/transcriptions?x=1" &&
          h.hasContentLength && h.contentLength == 12 && req.substr(end) == "body" &&
          h.headers["content-type"] == "multipart/form-data; boundary=b");
}

static void test_head_partial_is_incomplete() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_partial_is_incomplete",
          parseRequestHead("GET / HTTP/1.1\r\nHost: x\r\n", h, end) == HeadResult::Incomplete);
}

static void test_head_empty_is_incomplete() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_empty_is_incomplete", parseRequestHead("", h, end) == HeadResult::Incomplete);
}

static void test_head_over_limit_is_too_large() {
    RequestHead h; size_t end = 0;
    std::string req = "GET / HTTP/1.1\r\nX: " + std::string(kMaxHeadBytes, 'a');
    CHECK("test_head_over_limit_is_too_large", parseRequestHead(req, h, end) == HeadResult::TooLarge);
}

static void test_head_complete_but_over_limit_is_too_large() {
    RequestHead h; size_t end = 0;
    std::string req = "GET / HTTP/1.1\r\nX: " + std::string(kMaxHeadBytes, 'a') + "\r\n\r\n";
    CHECK("test_head_complete_but_over_limit_is_too_large",
          parseRequestHead(req, h, end) == HeadResult::TooLarge);
}

static void test_head_blank_request_line_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_blank_request_line_is_bad", parseRequestHead("\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_missing_version_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_missing_version_is_bad", parseRequestHead("GET /\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_unknown_version_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_unknown_version_is_bad",
          parseRequestHead("GET / HTTP/2.0\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_relative_target_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_relative_target_is_bad",
          parseRequestHead("GET x HTTP/1.1\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_header_without_colon_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_header_without_colon_is_bad",
          parseRequestHead("GET / HTTP/1.1\r\nNoColon\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_space_in_header_name_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_space_in_header_name_is_bad",
          parseRequestHead("GET / HTTP/1.1\r\nBad Name: x\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_negative_length_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_negative_length_is_bad",
          parseRequestHead("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", h, end) == HeadResult::Bad);
}

static void test_head_huge_length_is_bad() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_huge_length_is_bad",
          parseRequestHead("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n", h, end) ==
              HeadResult::Bad);
}

static void test_head_zero_length_parses() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_zero_length_parses",
          parseRequestHead("POST / HTTP/1.0\r\ncontent-length: 0\r\n\r\n", h, end) == HeadResult::Ok &&
          h.hasContentLength && h.contentLength == 0);
}

static void test_head_chunked_is_flagged() {
    RequestHead h; size_t end = 0;
    CHECK("test_head_chunked_is_flagged",
          parseRequestHead("POST / HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n", h, end) == HeadResult::Ok &&
          h.chunked && !h.hasContentLength);
}

// ── multipartBoundary ───────────────────────────────────────────────────────

static void test_boundary_plain_and_quoted() {
    CHECK("test_boundary_plain_and_quoted",
          multipartBoundary("multipart/form-data; boundary=abc") == "abc" &&
          multipartBoundary("Multipart/Form-Data; charset=utf-8; boundary=\"a b\"") == "a b");
}

static void test_boundary_wrong_type_is_empty() {
    CHECK("test_boundary_wrong_type_is_empty",
          multipartBoundary("application/json; boundary=abc").empty() && multipartBoundary("").empty());
}

static void test_boundary_missing_or_too_long_is_empty() {
    CHECK("test_boundary_missing_or_too_long_is_empty",
          multipartBoundary("multipart/form-data").empty() &&
          multipartBoundary("multipart/form-data; boundary=").empty() &&
          multipartBoundary("multipart/form-data; boundary=" + std::string(71, 'x')).empty() &&
          multipartBoundary("multipart/form-data; boundary=\"unterminated").empty());
}

static void test_boundary_seventy_chars_is_kept() {
    CHECK("test_boundary_seventy_chars_is_kept",
          multipartBoundary("multipart/form-data; boundary=" + std::string(70, 'x')).size() == 70);
}

// ── parseMultipart ──────────────────────────────────────────────────────────

static void test_multipart_file_and_fields() {
    std::string audio("RIFF\0\r\n--notb\x01\xff", 13);
    std::string body = form("XyZ", {
        "Content-Disposition: form-data; name=\"file\"; filename=\"speech.webm\"\r\n"
        "Content-Type: audio/webm\r\n\r\n" + audio,
        "Content-Disposition: form-data; name=\"prompt\"\r\n\r\nFileTree, harness",
        "Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1",
    });
    std::vector<FormPart> parts;
    bool ok = parseMultipart(body, "XyZ", parts);
    const FormPart *file = findPart(parts, "file");
    const FormPart *prompt = findPart(parts, "prompt");
    CHECK("test_multipart_file_and_fields",
          ok && parts.size() == 3 && file && file->filename == "speech.webm" &&
          file->contentType == "audio/webm" && file->body == audio && prompt &&
          prompt->body == "FileTree, harness" && !findPart(parts, "missing"));
}

static void test_multipart_preamble_and_epilogue_ignored() {
    std::string body = "preamble\r\n" + form("b", {"Content-Disposition: form-data; name=\"a\"\r\n\r\n1"}) +
                       "epilogue";
    std::vector<FormPart> parts;
    CHECK("test_multipart_preamble_and_epilogue_ignored",
          parseMultipart(body, "b", parts) && parts.size() == 1 && parts[0].body == "1");
}

static void test_multipart_empty_part_body() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_empty_part_body",
          parseMultipart(form("b", {"Content-Disposition: form-data; name=\"a\"\r\n\r\n"}), "b", parts) &&
          parts.size() == 1 && parts[0].body.empty());
}

static void test_multipart_no_parts() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_no_parts", parseMultipart("--b--\r\n", "b", parts) && parts.empty());
}

static void test_multipart_empty_body_fails() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_empty_body_fails", !parseMultipart("", "b", parts));
}

static void test_multipart_empty_boundary_fails() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_empty_boundary_fails", !parseMultipart("----\r\n", "", parts));
}

static void test_multipart_missing_close_fails() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_missing_close_fails",
          !parseMultipart("--b\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n1", "b", parts));
}

static void test_multipart_truncated_headers_fails() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_truncated_headers_fails",
          !parseMultipart("--b\r\nContent-Disposition: form-data; name=\"a\"", "b", parts));
}

static void test_multipart_wrong_boundary_fails() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_wrong_boundary_fails",
          !parseMultipart(form("b", {"Content-Disposition: form-data; name=\"a\"\r\n\r\n1"}), "c", parts));
}

static void test_multipart_boundary_glued_to_preamble_fails() {
    std::vector<FormPart> parts;
    CHECK("test_multipart_boundary_glued_to_preamble_fails",
          !parseMultipart("x--b\r\n\r\n1\r\n--b--", "b", parts));
}

static void test_multipart_large_body() {
    std::string big(5 * 1024 * 1024, 'a');
    std::vector<FormPart> parts;
    bool ok = parseMultipart(form("b", {"Content-Disposition: form-data; name=\"file\"\r\n\r\n" + big}), "b", parts);
    CHECK("test_multipart_large_body", ok && parts.size() == 1 && parts[0].body.size() == big.size());
}

// ── jsonString / responses ──────────────────────────────────────────────────

static void test_json_escapes_controls_and_quotes() {
    CHECK("test_json_escapes_controls_and_quotes",
          jsonString(std::string("a\"b\\c\nd\x01", 8)) == "\"a\\\"b\\\\c\\nd\\u0001\"" &&
          jsonString("") == "\"\"" && jsonString("héllo") == "\"héllo\"");
}

static void test_response_has_length_and_close() {
    std::string r = httpResponse(200, "application/json", "{\"text\":\"hi\"}");
    CHECK("test_response_has_length_and_close",
          r.rfind("HTTP/1.1 200 OK\r\n", 0) == 0 && r.find("Content-Length: 13\r\n") != std::string::npos &&
          r.find("Connection: close\r\n\r\n{\"text\":\"hi\"}") != std::string::npos);
}

static void test_error_response_shape() {
    std::string r = errorResponse(413, "too \"big\"");
    CHECK("test_error_response_shape",
          r.rfind("HTTP/1.1 413 Content Too Large\r\n", 0) == 0 &&
          r.find("{\"error\":{\"message\":\"too \\\"big\\\"\"}}") != std::string::npos);
}

// ── parseListenAddress ──────────────────────────────────────────────────────

static void test_listen_socket_paths() {
    ListenAddress a, b, c;
    CHECK("test_listen_socket_paths",
          parseListenAddress("/tmp/stt.sock", "/Users/me", a) && a.isUnix && a.path == "/tmp/stt.sock" &&
          parseListenAddress("~/.whisper/stt.sock", "/Users/me", b) && b.isUnix &&
          b.path == "/Users/me/.whisper/stt.sock" &&
          parseListenAddress("./stt.sock", "", c) && c.isUnix && c.path == "./stt.sock");
}

static void test_listen_ports() {
    ListenAddress a, b;
    CHECK("test_listen_ports",
          parseListenAddress("8000", "", a) && !a.isUnix && a.host == "127.0.0.1" && a.port == 8000 &&
          parseListenAddress("0.0.0.0:65535", "", b) && b.host == "0.0.0.0" && b.port == 65535);
}

static void test_listen_bad_values() {
    ListenAddress a;
    CHECK("test_listen_bad_values",
          !parseListenAddress("", "", a) && !parseListenAddress("0", "", a) &&
          !parseListenAddress("65536", "", a) && !parseListenAddress(":80", "", a) &&
          !parseListenAddress("host:", "", a) && !parseListenAddress("host:-1", "", a) &&
          !parseListenAddress("~/x.sock", "", a) && !parseListenAddress("~other/x.sock", "/h", a) &&
          !parseListenAddress("localhost", "", a));
}

// ── tidyTranscript ──────────────────────────────────────────────────────────

static void test_tidy_collapses_and_strips_markers() {
    CHECK("test_tidy_collapses_and_strips_markers",
          tidyTranscript("  Open the\n file tree. [BLANK_AUDIO] ") == "Open the file tree." &&
          tidyTranscript("") == "" && tidyTranscript(" [MUSIC] \t") == "" &&
          tidyTranscript("[BLANK_AUDIO][BLANK_AUDIO]a") == "a");
}

// ── truncateUtf8 / safeExtension / isLanguageCode ──────────────────────────

static void test_truncate_keeps_short_and_cuts_at_char_boundary() {
    std::string s = "ab\xC3\xA9";  // "abé": é is 2 bytes
    CHECK("test_truncate_keeps_short_and_cuts_at_char_boundary",
          truncateUtf8(s, 10) == s && truncateUtf8(s, 4) == s && truncateUtf8(s, 3) == "ab" &&
          truncateUtf8(s, 2) == "ab" && truncateUtf8(s, 0) == "" && truncateUtf8("", 0) == "");
}

static void test_truncate_four_byte_sequence() {
    std::string s = "a\xF0\x9F\x8E\xA4";  // "a🎤"
    CHECK("test_truncate_four_byte_sequence",
          truncateUtf8(s, 4) == "a" && truncateUtf8(s, 2) == "a" && truncateUtf8(s, 5) == s);
}

static void test_extension_known_and_odd_names() {
    CHECK("test_extension_known_and_odd_names",
          safeExtension("speech.webm") == "webm" && safeExtension("clip.M4A") == "m4a" &&
          safeExtension("a.b.wav") == "wav" && safeExtension("noext") == "bin" &&
          safeExtension("") == "bin" && safeExtension("trailing.") == "bin" &&
          safeExtension("x.toolong") == "bin" && safeExtension("x.../etc") == "bin" &&
          safeExtension("x.w/v") == "bin" && safeExtension("x.\xC3\xA9") == "bin");
}

static void test_language_codes() {
    CHECK("test_language_codes",
          isLanguageCode("en") && isLanguageCode("haw") && !isLanguageCode("") &&
          !isLanguageCode("e") && !isLanguageCode("engl") && !isLanguageCode("EN") &&
          !isLanguageCode("e1") && !isLanguageCode("en\n"));
}

int main() {
    std::printf("=== serve HTTP tests ===\n");
    test_head_post_with_length_parses();
    test_head_partial_is_incomplete();
    test_head_empty_is_incomplete();
    test_head_over_limit_is_too_large();
    test_head_complete_but_over_limit_is_too_large();
    test_head_blank_request_line_is_bad();
    test_head_missing_version_is_bad();
    test_head_unknown_version_is_bad();
    test_head_relative_target_is_bad();
    test_head_header_without_colon_is_bad();
    test_head_space_in_header_name_is_bad();
    test_head_negative_length_is_bad();
    test_head_huge_length_is_bad();
    test_head_zero_length_parses();
    test_head_chunked_is_flagged();
    test_boundary_plain_and_quoted();
    test_boundary_wrong_type_is_empty();
    test_boundary_missing_or_too_long_is_empty();
    test_boundary_seventy_chars_is_kept();
    test_multipart_file_and_fields();
    test_multipart_preamble_and_epilogue_ignored();
    test_multipart_empty_part_body();
    test_multipart_no_parts();
    test_multipart_empty_body_fails();
    test_multipart_empty_boundary_fails();
    test_multipart_missing_close_fails();
    test_multipart_truncated_headers_fails();
    test_multipart_wrong_boundary_fails();
    test_multipart_boundary_glued_to_preamble_fails();
    test_multipart_large_body();
    test_json_escapes_controls_and_quotes();
    test_response_has_length_and_close();
    test_error_response_shape();
    test_listen_socket_paths();
    test_listen_ports();
    test_listen_bad_values();
    test_tidy_collapses_and_strips_markers();
    test_truncate_keeps_short_and_cuts_at_char_boundary();
    test_truncate_four_byte_sequence();
    test_extension_known_and_odd_names();
    test_language_codes();
    std::printf("\n%d passed, %d failed\n", gPass, gFail);
    return gFail == 0 ? 0 : 1;
}
