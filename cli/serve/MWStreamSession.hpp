// cli/serve/MWStreamSession.hpp — live (streaming) transcription sessions for
// `metalwhisper serve`.
//
// A client opens a session, sends 16 kHz mono PCM16 audio in small pieces as
// it records, and reads back text as it goes: `committed` text that won't
// change, and a `partial` guess for the utterance still being spoken.
//
// The server keeps only the current utterance's audio. Each step it asks the
// VAD for per-window speech probabilities and planStep() decides what to do:
//   - a pause after speech: transcribe the utterance once more, commit the
//     text and drop that audio (the next utterance starts fresh);
//   - still speaking: re-transcribe the utterance so far as a partial;
//   - an utterance near Whisper's 30 s window: commit at its last short
//     silence (or a hard cut) so no single decode gets too long;
//   - silence only: drop it, keeping a little lead-in.
// So the cost per step stays bounded however long the client talks.
//
// Plain C++17 with no Apple dependencies (tests/test_serve_stream.cpp). The
// queues, the VAD and the transcriber live in cli/mw_serve.mm.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mwserve {

/// Sample rate of stream audio (and of Whisper's input).
constexpr size_t kStreamSampleRate = 16000;

/// Samples per VAD window: Silero VAD v5/v6 takes 512-sample windows at 16 kHz.
constexpr size_t kVadWindowSamples = 512;

/// Speech probability at or above which a window counts as speech
/// (Silero's default threshold).
constexpr float kSpeechThreshold = 0.5f;

/// Silence after speech that ends an utterance: 700 ms. Long enough to ride
/// over the gaps between words, short enough that text firms up quickly.
constexpr size_t kPauseSamples = kStreamSampleRate * 7 / 10;

/// Audio kept around speech when cutting: 200 ms, so word edges survive.
constexpr size_t kSpeechPadSamples = kStreamSampleRate / 5;

/// New audio needed before another partial pass: 800 ms.
constexpr size_t kPartialStepSamples = kStreamSampleRate * 8 / 10;

/// Longest utterance before a forced cut: 20 s, well inside Whisper's 30 s
/// window so the decode never truncates.
constexpr size_t kMaxUtteranceSamples = kStreamSampleRate * 20;

/// Shortest silence a forced cut may land in: 250 ms.
constexpr size_t kMinCutSilenceSamples = kStreamSampleRate / 4;

/// Leading silence kept when dropping silence: 300 ms.
constexpr size_t kLeadInSamples = kStreamSampleRate * 3 / 10;

/// Most audio a session may hold before appends are refused (429): 60 s.
/// Only reached if transcription falls far behind the client.
constexpr size_t kMaxPendingSamples = kStreamSampleRate * 60;

/// Longest whole recording a session keeps for a final pass with the main
/// model (serve --live-model): 10 minutes, ~19 MB as 16-bit samples. Longer
/// streams keep the live model's text instead.
constexpr size_t kMaxRecordingSamples = kStreamSampleRate * 60 * 10;

/// Committed text passed back as prompt context for the next utterance.
constexpr size_t kPromptContextBytes = 400;

/// Longest transcript a session keeps: 256 KiB (hours of speech).
constexpr size_t kMaxStreamTextBytes = 256 * 1024;

/// RMS level above which the energy fallback calls a window speech, used
/// when no Silero model is available. -40 dBFS.
constexpr float kEnergySpeechRms = 0.01f;

/// What a step should do with the utterance audio it was planned on.
enum class StepKind {
    /// Nothing worth transcribing yet.
    Idle,
    /// Transcribe [begin, end) and show it as the partial.
    Partial,
    /// Transcribe [begin, end), append it to the committed text and drop the
    /// first `consume` samples.
    Commit,
    /// Drop the first `consume` samples (silence) without transcribing.
    Drop,
};

struct StepPlan {
    StepKind kind = StepKind::Idle;
    size_t begin = 0;
    size_t end = 0;
    size_t consume = 0;
};

/// Decides a step for an utterance of `samples` samples whose VAD
/// probabilities are `speechProb` (one per kVadWindowSamples window; extra
/// entries are ignored, missing ones count as silence). `final` is set when
/// the client has ended the stream: everything left is committed or dropped.
StepPlan planStep(const std::vector<float> &speechProb, size_t samples, bool final);

/// Energy-based stand-in for the VAD: 1 for windows whose RMS reaches
/// kEnergySpeechRms, else 0.
std::vector<float> energySpeechProbabilities(const float *samples, size_t count);

/// One live transcription session's state.
class StreamSession {
public:
    StreamSession(std::string language, std::string prompt);

    /// Appends little-endian signed 16-bit mono samples. An odd trailing byte
    /// is kept for the next call. Returns false (and appends nothing) if the
    /// session would hold more than kMaxPendingSamples.
    bool appendPcm16(const std::string &bytes);

    /// The current utterance's audio (not yet committed or dropped).
    const std::vector<float> &audio() const { return audio_; }

    /// Whether enough new audio arrived since the last step to plan another.
    bool wantsStep() const { return audio_.size() >= stepped_ + kPartialStepSamples; }

    /// Records that a step was planned on the first `samples` samples.
    void markStepped(size_t samples) { stepped_ = samples; }

    /// Applies a finished step: Partial sets the partial text; Commit appends
    /// `text` to the committed text, clears the partial and drops audio;
    /// Drop drops audio; Idle does nothing.
    void apply(const StepPlan &plan, const std::string &text);

    /// Prompt for the next decode: the client's prompt (vocabulary) followed
    /// by the tail of the committed text, within kMaxPromptBytes.
    std::string decodePrompt() const;

    const std::string &language() const { return language_; }
    const std::string &committed() const { return committed_; }
    const std::string &partial() const { return partial_; }

    /// Committed and partial text joined.
    std::string text() const;

    /// Also keep every sample appended from now on (up to
    /// kMaxRecordingSamples), for a final pass over the whole recording.
    void keepRecording() { keepRecording_ = true; }

    /// Whether the whole recording was kept: keepRecording() was called
    /// (before any audio arrived), the stream stayed within
    /// kMaxRecordingSamples, and some audio arrived.
    bool hasRecording() const {
        return keepRecording_ && !recordingTruncated_ && !recording_.empty();
    }

    /// The kept recording as float samples in [-1, 1).
    std::vector<float> recording() const;

    /// Replaces the text with the final pass's: committed becomes `text`,
    /// the partial and any pending audio are dropped.
    void finish(const std::string &text);

    /// The client's prompt (vocabulary), without committed-text context.
    const std::string &prompt() const { return prompt_; }

    /// Seconds of audio received in total.
    double receivedSeconds() const { return (double)received_ / kStreamSampleRate; }

    /// `{"id":..,"text":..,"committed":..,"partial":..,"seconds":..,"done":..}`
    std::string stateJson(const std::string &id, bool done) const;

    /// Set while a step is queued or running for this session.
    bool busy = false;

    /// Set once the client ended or cancelled the stream: no more audio or
    /// background steps.
    bool ending = false;

    /// Last time (seconds, any monotonic clock) the client touched the session.
    double lastSeen = 0;

private:
    std::string language_;
    std::string prompt_;
    std::vector<float> audio_;
    size_t stepped_ = 0;
    uint64_t received_ = 0;
    bool hasOddByte_ = false;
    unsigned char oddByte_ = 0;
    std::string committed_;
    std::string partial_;
    bool keepRecording_ = false;
    bool recordingTruncated_ = false;
    std::vector<int16_t> recording_;
};

/// What a /v1/audio/streams path names.
enum class StreamRoute {
    None,
    /// /v1/audio/streams — POST opens a session.
    Collection,
    /// /v1/audio/streams/{id} — GET reads it, DELETE cancels it.
    Session,
    /// /v1/audio/streams/{id}/audio — POST appends PCM16.
    Audio,
    /// /v1/audio/streams/{id}/end — POST finishes and returns the final text.
    End,
};

/// Parses a request path; `id` is set for the per-session routes. Session
/// ids are 32 lowercase hex characters; anything else is None.
StreamRoute parseStreamPath(const std::string &path, std::string &id);

/// At most the last `maxBytes` of `s`, starting on a UTF-8 character
/// boundary and, where one is close, on a word boundary.
std::string utf8Tail(const std::string &s, size_t maxBytes);

}  // namespace mwserve
