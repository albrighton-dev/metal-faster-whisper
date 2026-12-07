// cli/serve/MWServeHTTP.cpp — see MWServeHTTP.hpp.

#include "MWServeHTTP.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>

namespace mwserve {

namespace {

const char kCRLF[] = "\r\n";
const char kHeadEnd[] = "\r\n\r\n";

std::string lower(std::string s) {
    for (char &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
    return s.substr(a, b - a);
}

/// Parses a non-negative decimal with no sign, spaces or overflow.
bool parseSize(const std::string &s, size_t &out) {
    if (s.empty() || s.size() > 19) return false;
    size_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (size_t)(c - '0');
    }
    out = v;
    return true;
}

/// A token character per RFC 9110 section 5.6.2 (method and header names).
bool isTokenChar(char c) {
    if (std::isalnum((unsigned char)c)) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

/// The value of `key` in a header's `; key=value` parameters ("" if absent).
std::string headerParam(const std::string &header, const std::string &key) {
    size_t pos = 0;
    while ((pos = header.find(';', pos)) != std::string::npos) {
        pos++;
        size_t eq = header.find('=', pos);
        if (eq == std::string::npos) break;
        std::string k = lower(trim(header.substr(pos, eq - pos)));
        size_t vStart = eq + 1;
        std::string v;
        if (vStart < header.size() && header[vStart] == '"') {
            size_t close = header.find('"', vStart + 1);
            if (close == std::string::npos) return "";
            v = header.substr(vStart + 1, close - vStart - 1);
            pos = close + 1;
        } else {
            size_t end = header.find(';', vStart);
            v = trim(header.substr(vStart, end == std::string::npos ? std::string::npos : end - vStart));
            pos = end == std::string::npos ? header.size() : end;
        }
        if (k == key) return v;
    }
    return "";
}

const char *reasonPhrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Content Too Large";
        case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Content";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Unknown";
    }
}

}  // namespace

HeadResult parseRequestHead(const std::string &buffer, RequestHead &out, size_t &headEnd) {
    size_t end = buffer.find(kHeadEnd);
    if (end == std::string::npos) {
        return buffer.size() > kMaxHeadBytes ? HeadResult::TooLarge : HeadResult::Incomplete;
    }
    if (end > kMaxHeadBytes) return HeadResult::TooLarge;

    RequestHead head;
    size_t lineEnd = buffer.find(kCRLF);
    std::string requestLine = buffer.substr(0, lineEnd);
    size_t sp1 = requestLine.find(' ');
    size_t sp2 = sp1 == std::string::npos ? std::string::npos : requestLine.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos || sp1 == 0 || sp2 == sp1 + 1)
        return HeadResult::Bad;
    head.method = requestLine.substr(0, sp1);
    for (char c : head.method)
        if (!isTokenChar(c)) return HeadResult::Bad;
    head.target = requestLine.substr(sp1 + 1, sp2 - sp1 - 1);
    if (head.target[0] != '/') return HeadResult::Bad;
    std::string version = requestLine.substr(sp2 + 1);
    if (version != "HTTP/1.1" && version != "HTTP/1.0") return HeadResult::Bad;
    size_t q = head.target.find('?');
    head.path = head.target.substr(0, q);

    size_t pos = lineEnd + 2;
    while (pos < end + 2) {
        size_t next = buffer.find(kCRLF, pos);
        std::string line = buffer.substr(pos, next - pos);
        pos = next + 2;
        if (line.empty()) break;
        size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) return HeadResult::Bad;
        std::string name = line.substr(0, colon);
        for (char c : name)
            if (!isTokenChar(c)) return HeadResult::Bad;
        head.headers[lower(name)] = trim(line.substr(colon + 1));
    }

    auto te = head.headers.find("transfer-encoding");
    if (te != head.headers.end() && lower(te->second).find("chunked") != std::string::npos)
        head.chunked = true;
    auto cl = head.headers.find("content-length");
    if (cl != head.headers.end()) {
        if (!parseSize(cl->second, head.contentLength)) return HeadResult::Bad;
        head.hasContentLength = true;
    }

    out = head;
    headEnd = end + 4;
    return HeadResult::Ok;
}

std::string multipartBoundary(const std::string &contentType) {
    size_t semi = contentType.find(';');
    std::string type = lower(trim(contentType.substr(0, semi)));
    if (type != "multipart/form-data") return "";
    std::string boundary = headerParam(contentType, "boundary");
    // RFC 2046 section 5.1.1: 1 to 70 characters.
    if (boundary.empty() || boundary.size() > 70) return "";
    return boundary;
}

bool parseMultipart(const std::string &body, const std::string &boundary,
                    std::vector<FormPart> &out) {
    if (boundary.empty()) return false;
    const std::string delimiter = "--" + boundary;
    const std::string between = std::string(kCRLF) + delimiter;

    size_t pos = body.find(delimiter);
    if (pos == std::string::npos) return false;
    // Anything before the first delimiter is preamble; it must end there or
    // at a CRLF (RFC 2046 section 5.1.1).
    if (pos != 0 && (pos < 2 || body.compare(pos - 2, 2, kCRLF) != 0)) return false;
    pos += delimiter.size();

    std::vector<FormPart> parts;
    while (true) {
        if (body.compare(pos, 2, "--") == 0) {
            out = parts;
            return true;  // Closing delimiter: the rest is epilogue.
        }
        // Optional transport padding, then CRLF.
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) pos++;
        if (body.compare(pos, 2, kCRLF) != 0) return false;
        pos += 2;

        size_t headersEnd = body.find(kHeadEnd, pos);
        size_t partEnd;
        std::string headers;
        if (body.compare(pos, 2, kCRLF) == 0) {
            // A part with no headers at all.
            headersEnd = pos;
            partEnd = body.find(between, pos + 2);
            if (partEnd == std::string::npos) return false;
        } else {
            if (headersEnd == std::string::npos) return false;
            headers = body.substr(pos, headersEnd - pos);
            partEnd = body.find(between, headersEnd + 4);
            if (partEnd == std::string::npos) return false;
        }
        size_t contentStart = headers.empty() ? headersEnd + 2 : headersEnd + 4;

        FormPart part;
        size_t hp = 0;
        while (hp <= headers.size()) {
            size_t hn = headers.find(kCRLF, hp);
            std::string line = headers.substr(hp, hn == std::string::npos ? std::string::npos : hn - hp);
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string name = lower(trim(line.substr(0, colon)));
                std::string value = trim(line.substr(colon + 1));
                if (name == "content-disposition") {
                    part.name = headerParam(value, "name");
                    part.filename = headerParam(value, "filename");
                } else if (name == "content-type") {
                    part.contentType = value;
                }
            }
            if (hn == std::string::npos) break;
            hp = hn + 2;
        }
        part.body = body.substr(contentStart, partEnd - contentStart);
        parts.push_back(std::move(part));
        pos = partEnd + between.size();
    }
}

const FormPart *findPart(const std::vector<FormPart> &parts, const std::string &name) {
    for (const FormPart &p : parts)
        if (p.name == name) return &p;
    return nullptr;
}

std::string jsonString(const std::string &s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;  // UTF-8 bytes pass through.
                }
        }
    }
    out += "\"";
    return out;
}

std::string httpResponse(int status, const std::string &contentType, const std::string &body) {
    std::string out = "HTTP/1.1 " + std::to_string(status) + " " + reasonPhrase(status) + kCRLF;
    out += "Content-Type: " + contentType + kCRLF;
    out += "Content-Length: " + std::to_string(body.size()) + kCRLF;
    out += std::string("Connection: close") + kCRLF + kCRLF;
    out += body;
    return out;
}

std::string errorResponse(int status, const std::string &message) {
    return httpResponse(status, "application/json",
                        "{\"error\":{\"message\":" + jsonString(message) + "}}");
}

bool parseListenAddress(const std::string &value, const std::string &home, ListenAddress &out) {
    if (value.empty()) return false;
    ListenAddress addr;
    if (value.find('/') != std::string::npos || value[0] == '~' || value[0] == '.') {
        addr.isUnix = true;
        if (value.compare(0, 2, "~/") == 0) {
            if (home.empty()) return false;
            addr.path = home + value.substr(1);
        } else if (value[0] == '~') {
            return false;  // ~user is not expanded.
        } else {
            addr.path = value;
        }
        out = addr;
        return true;
    }
    std::string portText = value;
    addr.host = "127.0.0.1";
    size_t colon = value.rfind(':');
    if (colon != std::string::npos) {
        addr.host = value.substr(0, colon);
        portText = value.substr(colon + 1);
        if (addr.host.empty()) return false;
    }
    size_t port = 0;
    if (!parseSize(portText, port) || port < 1 || port > 65535) return false;
    addr.port = (int)port;
    out = addr;
    return true;
}

std::string tidyTranscript(const std::string &text) {
    static const char *const kMarkers[] = {"[BLANK_AUDIO]", "[MUSIC]", "[NOISE]", "[SILENCE]"};
    std::string s = text;
    for (const char *marker : kMarkers) {
        std::string m = marker;
        size_t at;
        while ((at = s.find(m)) != std::string::npos) s.erase(at, m.size());
    }
    std::string out;
    bool space = false;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            space = true;
        } else {
            if (space && !out.empty()) out += ' ';
            space = false;
            out += (char)c;
        }
    }
    return out;
}

std::string truncateUtf8(const std::string &s, size_t maxBytes) {
    if (s.size() <= maxBytes) return s;
    size_t cut = maxBytes;
    // Step back over continuation bytes (10xxxxxx) to the start of the
    // sequence that straddles the cut, and drop it.
    while (cut > 0 && ((unsigned char)s[cut] & 0xC0) == 0x80) cut--;
    return s.substr(0, cut);
}

std::string safeExtension(const std::string &filename) {
    // Longest extension we keep: "aiff", "flac", "webm" need 4; 5 leaves room.
    constexpr size_t kMaxExtensionChars = 5;
    size_t dot = filename.rfind('.');
    if (dot == std::string::npos) return "bin";
    std::string ext = lower(filename.substr(dot + 1));
    if (ext.empty() || ext.size() > kMaxExtensionChars) return "bin";
    for (char c : ext)
        if (!std::isalnum((unsigned char)c) || (unsigned char)c > 0x7F) return "bin";
    return ext;
}

bool isLanguageCode(const std::string &code) {
    if (code.size() < 2 || code.size() > 3) return false;
    for (char c : code)
        if (c < 'a' || c > 'z') return false;
    return true;
}

}  // namespace mwserve
