// cli/serve/MWStreamSession.cpp — see MWStreamSession.hpp.

#include "MWStreamSession.hpp"

#include "MWServeHTTP.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mwserve {

namespace {

bool isSpeech(const std::vector<float> &prob, size_t window) {
    return window < prob.size() && prob[window] >= kSpeechThreshold;
}

/// Seconds formatted for JSON with millisecond precision.
std::string jsonSeconds(double seconds) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3f", seconds);
    return buf;
}

/// `a` and `b` joined with one space, either may be empty.
std::string joinText(const std::string &a, const std::string &b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    return a + " " + b;
}

}  // namespace

StepPlan planStep(const std::vector<float> &speechProb, size_t samples, bool final) {
    StepPlan plan;
    if (samples == 0) return plan;
    const size_t windows = (samples + kVadWindowSamples - 1) / kVadWindowSamples;

    size_t first = windows;
    size_t last = windows;
    for (size_t w = 0; w < windows; w++) {
        if (!isSpeech(speechProb, w)) continue;
        if (first == windows) first = w;
        last = w;
    }

    if (first == windows) {
        // Silence only.
        if (final) {
            plan.kind = StepKind::Drop;
            plan.consume = samples;
        } else if (samples > kPauseSamples + kLeadInSamples) {
            plan.kind = StepKind::Drop;
            plan.consume = samples - kLeadInSamples;
        }
        return plan;
    }

    const size_t speechStart = first * kVadWindowSamples;
    const size_t speechEnd = std::min(samples, (last + 1) * kVadWindowSamples);
    plan.begin = speechStart > kSpeechPadSamples ? speechStart - kSpeechPadSamples : 0;

    if (final) {
        plan.kind = StepKind::Commit;
        plan.end = samples;
        plan.consume = samples;
        return plan;
    }

    if (samples - speechEnd >= kPauseSamples) {
        plan.kind = StepKind::Commit;
        plan.end = std::min(samples, speechEnd + kSpeechPadSamples);
        plan.consume = plan.end;
        return plan;
    }

    if (samples - plan.begin >= kMaxUtteranceSamples) {
        // Cut in the middle of the last long-enough silence inside the speech,
        // or hard at the limit if there is none.
        const size_t minRun = (kMinCutSilenceSamples + kVadWindowSamples - 1) / kVadWindowSamples;
        size_t cut = 0;
        size_t run = 0;
        for (size_t w = first; w <= last; w++) {
            if (isSpeech(speechProb, w)) {
                if (run >= minRun) cut = (w - run / 2) * kVadWindowSamples;
                run = 0;
            } else {
                run++;
            }
        }
        if (cut <= plan.begin) cut = plan.begin + kMaxUtteranceSamples;
        cut = std::min(cut, samples);
        plan.kind = StepKind::Commit;
        plan.end = cut;
        plan.consume = cut;
        return plan;
    }

    plan.kind = StepKind::Partial;
    plan.end = samples;
    return plan;
}

std::vector<float> energySpeechProbabilities(const float *samples, size_t count) {
    std::vector<float> out;
    if (!samples) return out;
    out.reserve((count + kVadWindowSamples - 1) / kVadWindowSamples);
    for (size_t start = 0; start < count; start += kVadWindowSamples) {
        const size_t end = std::min(count, start + kVadWindowSamples);
        double sum = 0;
        for (size_t i = start; i < end; i++) {
            const float v = samples[i];
            if (std::isfinite(v)) sum += (double)v * v;
        }
        const double rms = std::sqrt(sum / (double)(end - start));
        out.push_back(rms >= kEnergySpeechRms ? 1.0f : 0.0f);
    }
    return out;
}

StreamSession::StreamSession(std::string language, std::string prompt)
    : language_(std::move(language)), prompt_(truncateUtf8(prompt, kMaxPromptBytes)) {}

bool StreamSession::appendPcm16(const std::string &bytes) {
    const size_t total = bytes.size() + (hasOddByte_ ? 1 : 0);
    const size_t count = total / 2;
    if (audio_.size() + count > kMaxPendingSamples) return false;

    audio_.reserve(audio_.size() + count);
    size_t i = 0;
    const bool record = keepRecording_ && !recordingTruncated_;
    if (record && recording_.size() + count > kMaxRecordingSamples) {
        recordingTruncated_ = true;
        std::vector<int16_t>().swap(recording_);
    }
    const bool keep = keepRecording_ && !recordingTruncated_;
    auto sample = [&](unsigned char lo, unsigned char hi) {
        const int16_t v = (int16_t)(uint16_t)(lo | (hi << 8));
        if (keep) recording_.push_back(v);
        return (float)v / 32768.0f;
    };
    if (hasOddByte_ && !bytes.empty()) {
        audio_.push_back(sample(oddByte_, (unsigned char)bytes[0]));
        hasOddByte_ = false;
        i = 1;
    }
    for (; i + 1 < bytes.size(); i += 2) {
        audio_.push_back(sample((unsigned char)bytes[i], (unsigned char)bytes[i + 1]));
    }
    if (i < bytes.size()) {
        hasOddByte_ = true;
        oddByte_ = (unsigned char)bytes[i];
    }
    received_ += count;
    return true;
}

void StreamSession::apply(const StepPlan &plan, const std::string &text) {
    switch (plan.kind) {
        case StepKind::Idle:
            return;
        case StepKind::Partial:
            partial_ = tidyTranscript(text);
            return;
        case StepKind::Commit: {
            std::string joined = joinText(committed_, tidyTranscript(text));
            // Keep the newest text if a session runs for hours.
            committed_ = joined.size() > kMaxStreamTextBytes ? utf8Tail(joined, kMaxStreamTextBytes)
                                                             : joined;
            partial_.clear();
            break;
        }
        case StepKind::Drop:
            break;
    }
    const size_t consume = std::min(plan.consume, audio_.size());
    audio_.erase(audio_.begin(), audio_.begin() + (std::ptrdiff_t)consume);
    stepped_ = stepped_ > consume ? stepped_ - consume : 0;
}

std::string StreamSession::decodePrompt() const {
    const std::string context = utf8Tail(committed_, kPromptContextBytes);
    if (context.empty()) return prompt_;
    const size_t room = kMaxPromptBytes - context.size();
    const std::string vocabulary = room > 1 ? truncateUtf8(prompt_, room - 1) : std::string();
    return joinText(vocabulary, context);
}

std::string StreamSession::text() const { return joinText(committed_, partial_); }

std::vector<float> StreamSession::recording() const {
    std::vector<float> out;
    out.reserve(recording_.size());
    for (int16_t v : recording_) out.push_back((float)v / 32768.0f);
    return out;
}

void StreamSession::finish(const std::string &text) {
    const std::string tidy = tidyTranscript(text);
    committed_ = tidy.size() > kMaxStreamTextBytes ? utf8Tail(tidy, kMaxStreamTextBytes) : tidy;
    partial_.clear();
    audio_.clear();
    stepped_ = 0;
}

std::string StreamSession::stateJson(const std::string &id, bool done) const {
    return "{\"id\":" + jsonString(id) + ",\"text\":" + jsonString(text()) +
           ",\"committed\":" + jsonString(committed_) + ",\"partial\":" + jsonString(partial_) +
           ",\"seconds\":" + jsonSeconds(receivedSeconds()) + ",\"done\":" + (done ? "true" : "false") +
           "}";
}

StreamRoute parseStreamPath(const std::string &path, std::string &id) {
    static const std::string kPrefix = "/v1/audio/streams";
    id.clear();
    if (path.compare(0, kPrefix.size(), kPrefix) != 0) return StreamRoute::None;
    std::string rest = path.substr(kPrefix.size());
    if (rest.empty() || rest == "/") return StreamRoute::Collection;
    if (rest[0] != '/') return StreamRoute::None;
    rest.erase(0, 1);

    constexpr size_t kIdLength = 32;
    if (rest.size() < kIdLength) return StreamRoute::None;
    for (size_t i = 0; i < kIdLength; i++) {
        const char c = rest[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return StreamRoute::None;
    }
    const std::string action = rest.substr(kIdLength);
    StreamRoute route = StreamRoute::None;
    if (action.empty()) route = StreamRoute::Session;
    else if (action == "/audio") route = StreamRoute::Audio;
    else if (action == "/end") route = StreamRoute::End;
    if (route != StreamRoute::None) id = rest.substr(0, kIdLength);
    return route;
}

std::string utf8Tail(const std::string &s, size_t maxBytes) {
    if (s.size() <= maxBytes) return s;
    size_t start = s.size() - maxBytes;
    // Skip continuation bytes (10xxxxxx) so we start on a character.
    while (start < s.size() && ((unsigned char)s[start] & 0xC0) == 0x80) start++;
    // Prefer starting after a space if one is near (within 32 bytes).
    constexpr size_t kWordSearchBytes = 32;
    const size_t limit = std::min(s.size(), start + kWordSearchBytes);
    for (size_t i = start; i < limit; i++) {
        if (s[i] == ' ') {
            start = i + 1;
            break;
        }
    }
    return s.substr(start);
}

}  // namespace mwserve
