// tests/test_serve_stream.cpp — Tier 1 tests for cli/serve/MWStreamSession
// (live transcription sessions). No model, no GPU.
//
// Plain C++17, so it also builds off macOS:
//   c++ -std=c++17 -I cli/serve tests/test_serve_stream.cpp
//       cli/serve/MWStreamSession.cpp cli/serve/MWServeHTTP.cpp

#include "MWStreamSession.hpp"
#include "MWServeHTTP.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace mwserve;

static int gPass = 0;
static int gFail = 0;

#define CHECK(name, cond) do { \
    if (cond) { std::printf("  PASS: %s\n", name); gPass++; } \
    else { std::printf("  FAIL: %s (%s:%d)\n", name, __FILE__, __LINE__); gFail++; } \
} while (0)

static const size_t W = kVadWindowSamples;

/// Probabilities for `windows` windows, speech where `pattern` has '#'
/// (pattern is repeated cyclically only if `windows` is larger).
static std::vector<float> probs(const std::string &pattern) {
    std::vector<float> p;
    for (char c : pattern) p.push_back(c == '#' ? 0.9f : 0.1f);
    return p;
}

static std::vector<float> repeat(float value, size_t windows) {
    return std::vector<float>(windows, value);
}

static std::string pcm16(const std::vector<int16_t> &samples) {
    std::string out;
    for (int16_t s : samples) {
        out.push_back((char)(s & 0xff));
        out.push_back((char)((s >> 8) & 0xff));
    }
    return out;
}

static bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

// ── planStep ────────────────────────────────────────────────────────────────

static void test_plan_zero_samples_is_idle() {
    StepPlan p = planStep(probs("###"), 0, false);
    CHECK("test_plan_zero_samples_is_idle", p.kind == StepKind::Idle && p.consume == 0);
}

static void test_plan_zero_samples_final_is_idle() {
    StepPlan p = planStep({}, 0, true);
    CHECK("test_plan_zero_samples_final_is_idle", p.kind == StepKind::Idle);
}

static void test_plan_short_silence_is_idle() {
    size_t n = kPauseSamples + kLeadInSamples;  // exactly at the limit: keep
    StepPlan p = planStep(repeat(0.0f, n / W + 1), n, false);
    CHECK("test_plan_short_silence_is_idle", p.kind == StepKind::Idle);
}

static void test_plan_long_silence_drops_keeping_lead_in() {
    size_t n = kPauseSamples + kLeadInSamples + 1;
    StepPlan p = planStep(repeat(0.0f, n / W + 1), n, false);
    CHECK("test_plan_long_silence_drops_keeping_lead_in",
          p.kind == StepKind::Drop && p.consume == n - kLeadInSamples);
}

static void test_plan_silence_final_drops_all() {
    StepPlan p = planStep(repeat(0.0f, 4), 4 * W, true);
    CHECK("test_plan_silence_final_drops_all", p.kind == StepKind::Drop && p.consume == 4 * W);
}

static void test_plan_missing_probabilities_count_as_silence() {
    StepPlan p = planStep({}, kStreamSampleRate * 2, false);
    CHECK("test_plan_missing_probabilities_count_as_silence", p.kind == StepKind::Drop);
}

static void test_plan_threshold_is_inclusive() {
    std::vector<float> at(10, 0.0f), below(10, 0.0f);
    at[9] = kSpeechThreshold;
    below[9] = std::nextafter(kSpeechThreshold, 0.0f);
    StepPlan a = planStep(at, 10 * W, false);
    StepPlan b = planStep(below, 10 * W, false);
    CHECK("test_plan_threshold_is_inclusive", a.kind == StepKind::Partial && b.kind == StepKind::Idle);
}

static void test_plan_nan_probability_is_silence() {
    std::vector<float> p(10, std::numeric_limits<float>::quiet_NaN());
    StepPlan s = planStep(p, 10 * W, false);
    CHECK("test_plan_nan_probability_is_silence", s.kind == StepKind::Idle);
}

static void test_plan_speaking_is_partial_from_padded_start() {
    // 10 silent windows then speech to the end.
    std::vector<float> p = probs("..........##########");
    StepPlan s = planStep(p, 20 * W, false);
    CHECK("test_plan_speaking_is_partial_from_padded_start",
          s.kind == StepKind::Partial && s.begin == 10 * W - kSpeechPadSamples && s.end == 20 * W &&
          s.consume == 0);
}

static void test_plan_speech_at_start_begins_at_zero() {
    StepPlan s = planStep(probs("####"), 4 * W, false);
    CHECK("test_plan_speech_at_start_begins_at_zero", s.kind == StepKind::Partial && s.begin == 0);
}

static void test_plan_pause_commits_with_pad() {
    size_t speechWindows = 20;
    size_t silenceWindows = kPauseSamples / W + 1;
    std::vector<float> p = repeat(0.9f, speechWindows);
    p.resize(speechWindows + silenceWindows, 0.1f);
    size_t n = p.size() * W;
    StepPlan s = planStep(p, n, false);
    size_t speechEnd = speechWindows * W;
    CHECK("test_plan_pause_commits_with_pad",
          s.kind == StepKind::Commit && s.begin == 0 && s.end == speechEnd + kSpeechPadSamples &&
          s.consume == s.end);
}

static void test_plan_pause_one_sample_short_stays_partial() {
    size_t speechEnd = 20 * W;
    size_t n = speechEnd + kPauseSamples - 1;
    std::vector<float> p = repeat(0.9f, 20);
    p.resize(n / W + 1, 0.1f);
    StepPlan s = planStep(p, n, false);
    CHECK("test_plan_pause_one_sample_short_stays_partial", s.kind == StepKind::Partial);
}

static void test_plan_pause_exact_commits() {
    size_t speechEnd = 20 * W;
    size_t n = speechEnd + kPauseSamples;
    std::vector<float> p = repeat(0.9f, 20);
    p.resize(n / W + 1, 0.1f);
    StepPlan s = planStep(p, n, false);
    CHECK("test_plan_pause_exact_commits", s.kind == StepKind::Commit);
}

static void test_plan_final_commits_everything() {
    StepPlan s = planStep(probs("..........####"), 14 * W, true);
    CHECK("test_plan_final_commits_everything",
          s.kind == StepKind::Commit && s.end == 14 * W && s.consume == 14 * W &&
          s.begin == 10 * W - kSpeechPadSamples);
}

static void test_plan_partial_window_at_end_is_clamped() {
    // The last window is only half full; speech in it must not end past n.
    size_t n = 3 * W + W / 2;
    StepPlan s = planStep(probs("####"), n, true);
    CHECK("test_plan_partial_window_at_end_is_clamped", s.end == n && s.consume == n);
}

static void test_plan_long_utterance_cuts_in_last_silence() {
    // Speech for the whole max length, with one 10-window gap at ~10 s and
    // one at ~15 s: the cut lands in the middle of the later gap.
    size_t windows = kMaxUtteranceSamples / W + 2;
    std::vector<float> p = repeat(0.9f, windows);
    size_t gapA = (kStreamSampleRate * 10) / W, gapB = (kStreamSampleRate * 15) / W;
    for (size_t i = 0; i < 10; i++) { p[gapA + i] = 0.1f; p[gapB + i] = 0.1f; }
    StepPlan s = planStep(p, windows * W, false);
    CHECK("test_plan_long_utterance_cuts_in_last_silence",
          s.kind == StepKind::Commit && s.end == (gapB + 10 - 5) * W && s.consume == s.end);
}

static void test_plan_long_utterance_ignores_short_gaps() {
    size_t windows = kMaxUtteranceSamples / W + 2;
    std::vector<float> p = repeat(0.9f, windows);
    size_t minRun = (kMinCutSilenceSamples + W - 1) / W;
    size_t gap = (kStreamSampleRate * 10) / W;
    for (size_t i = 0; i + 1 < minRun; i++) p[gap + i] = 0.1f;  // one window too short
    StepPlan s = planStep(p, windows * W, false);
    CHECK("test_plan_long_utterance_ignores_short_gaps",
          s.kind == StepKind::Commit && s.end == kMaxUtteranceSamples);
}

static void test_plan_long_utterance_without_gaps_hard_cuts() {
    size_t windows = kMaxUtteranceSamples / W + 5;
    StepPlan s = planStep(repeat(0.9f, windows), windows * W, false);
    CHECK("test_plan_long_utterance_without_gaps_hard_cuts",
          s.kind == StepKind::Commit && s.begin == 0 && s.end == kMaxUtteranceSamples &&
          s.consume == kMaxUtteranceSamples);
}

static void test_plan_long_utterance_hard_cut_counts_from_begin() {
    // Leading silence shifts the hard cut along with the utterance start.
    size_t lead = 50;
    size_t windows = lead + kMaxUtteranceSamples / W + 5;
    std::vector<float> p = repeat(0.9f, windows);
    for (size_t i = 0; i < lead; i++) p[i] = 0.1f;
    StepPlan s = planStep(p, windows * W, false);
    size_t begin = lead * W - kSpeechPadSamples;
    CHECK("test_plan_long_utterance_hard_cut_counts_from_begin",
          s.kind == StepKind::Commit && s.begin == begin && s.end == begin + kMaxUtteranceSamples);
}

static void test_plan_one_window_below_max_is_partial() {
    size_t n = kMaxUtteranceSamples - 1;
    StepPlan s = planStep(repeat(0.9f, n / W + 1), n, false);
    CHECK("test_plan_one_window_below_max_is_partial", s.kind == StepKind::Partial);
}

// ── energySpeechProbabilities ───────────────────────────────────────────────

static void test_energy_null_is_empty() {
    CHECK("test_energy_null_is_empty", energySpeechProbabilities(nullptr, 100).empty());
}

static void test_energy_zero_count_is_empty() {
    float x = 1;
    CHECK("test_energy_zero_count_is_empty", energySpeechProbabilities(&x, 0).empty());
}

static void test_energy_windows_and_levels() {
    std::vector<float> audio(2 * W + 1, 0.0f);
    for (size_t i = W; i < 2 * W; i++) audio[i] = 0.5f;
    audio[2 * W] = 0.5f;  // a one-sample last window
    std::vector<float> p = energySpeechProbabilities(audio.data(), audio.size());
    CHECK("test_energy_windows_and_levels",
          p.size() == 3 && p[0] == 0.0f && p[1] == 1.0f && p[2] == 1.0f);
}

static void test_energy_quiet_is_silence() {
    std::vector<float> audio(W, kEnergySpeechRms * 0.5f);
    std::vector<float> p = energySpeechProbabilities(audio.data(), audio.size());
    CHECK("test_energy_quiet_is_silence", p.size() == 1 && p[0] == 0.0f);
}

static void test_energy_ignores_nan_and_inf() {
    std::vector<float> audio(W, 0.0f);
    audio[0] = std::numeric_limits<float>::quiet_NaN();
    audio[1] = std::numeric_limits<float>::infinity();
    audio[2] = -std::numeric_limits<float>::infinity();
    std::vector<float> p = energySpeechProbabilities(audio.data(), audio.size());
    CHECK("test_energy_ignores_nan_and_inf", p.size() == 1 && p[0] == 0.0f);
}

// ── StreamSession: audio ────────────────────────────────────────────────────

static void test_append_empty_is_noop() {
    StreamSession s("", "");
    CHECK("test_append_empty_is_noop", s.appendPcm16("") && s.audio().empty() && s.receivedSeconds() == 0);
}

static void test_append_converts_little_endian() {
    StreamSession s("", "");
    s.appendPcm16(pcm16({0, 16384, -32768, 32767, -1}));
    const std::vector<float> &a = s.audio();
    CHECK("test_append_converts_little_endian",
          a.size() == 5 && near(a[0], 0) && near(a[1], 0.5f) && near(a[2], -1.0f) &&
          near(a[3], 32767.0f / 32768.0f) && near(a[4], -1.0f / 32768.0f));
}

static void test_append_odd_byte_carries_over() {
    StreamSession s("", "");
    std::string bytes = pcm16({1000, -2000});
    s.appendPcm16(bytes.substr(0, 3));
    bool afterFirst = s.audio().size() == 1;
    s.appendPcm16(bytes.substr(3));
    CHECK("test_append_odd_byte_carries_over",
          afterFirst && s.audio().size() == 2 && near(s.audio()[1], -2000.0f / 32768.0f));
}

static void test_append_single_bytes_one_at_a_time() {
    StreamSession s("", "");
    std::string bytes = pcm16({12345, -12345, 7});
    for (char c : bytes) s.appendPcm16(std::string(1, c));
    CHECK("test_append_single_bytes_one_at_a_time",
          s.audio().size() == 3 && near(s.audio()[0], 12345.0f / 32768.0f) &&
          near(s.audio()[2], 7.0f / 32768.0f));
}

static void test_append_refuses_over_limit() {
    StreamSession s("", "");
    std::string full(kMaxPendingSamples * 2, '\0');
    bool fits = s.appendPcm16(full);
    bool over = s.appendPcm16(std::string(2, '\0'));
    CHECK("test_append_refuses_over_limit",
          fits && !over && s.audio().size() == kMaxPendingSamples);
}

static void test_append_refused_counts_nothing() {
    StreamSession s("", "");
    bool r = s.appendPcm16(std::string((kMaxPendingSamples + 1) * 2, '\0'));
    CHECK("test_append_refused_counts_nothing", !r && s.audio().empty() && s.receivedSeconds() == 0);
}

static void test_received_seconds_counts_dropped_audio() {
    StreamSession s("", "");
    s.appendPcm16(std::string(kStreamSampleRate * 2 * 2, '\0'));
    StepPlan drop;
    drop.kind = StepKind::Drop;
    drop.consume = kStreamSampleRate;
    s.apply(drop, "");
    CHECK("test_received_seconds_counts_dropped_audio",
          std::fabs(s.receivedSeconds() - 2.0) < 1e-9 && s.audio().size() == kStreamSampleRate);
}

static void test_wants_step_after_enough_new_audio() {
    StreamSession s("", "");
    s.appendPcm16(std::string((kPartialStepSamples - 1) * 2, '\0'));
    bool before = s.wantsStep();
    s.appendPcm16(std::string(2, '\0'));
    bool at = s.wantsStep();
    s.markStepped(s.audio().size());
    bool after = s.wantsStep();
    CHECK("test_wants_step_after_enough_new_audio", !before && at && !after);
}

static void test_commit_shifts_stepped_mark() {
    StreamSession s("", "");
    s.appendPcm16(std::string(kPartialStepSamples * 2 * 2, '\0'));  // 2 steps' worth
    s.markStepped(s.audio().size());
    StepPlan c;
    c.kind = StepKind::Commit;
    c.consume = kPartialStepSamples;
    s.apply(c, "hi");
    // Remaining audio was all seen already: no new step until more arrives.
    CHECK("test_commit_shifts_stepped_mark", !s.wantsStep() && s.audio().size() == kPartialStepSamples);
}

static void test_consume_more_than_held_is_clamped() {
    StreamSession s("", "");
    s.appendPcm16(pcm16({1, 2, 3}));
    StepPlan d;
    d.kind = StepKind::Drop;
    d.consume = 1000;
    s.apply(d, "");
    CHECK("test_consume_more_than_held_is_clamped", s.audio().empty());
}

static void test_consume_keeps_newer_audio_in_order() {
    StreamSession s("", "");
    s.appendPcm16(pcm16({100, 200, 300, 400}));
    StepPlan d;
    d.kind = StepKind::Drop;
    d.consume = 2;
    s.apply(d, "");
    CHECK("test_consume_keeps_newer_audio_in_order",
          s.audio().size() == 2 && near(s.audio()[0], 300.0f / 32768.0f));
}

// ── StreamSession: text ─────────────────────────────────────────────────────

static void test_partial_then_commit_text() {
    StreamSession s("en", "");
    StepPlan part; part.kind = StepKind::Partial;
    StepPlan com; com.kind = StepKind::Commit;
    s.apply(part, "  hello  wor ");
    bool partialOk = s.partial() == "hello wor" && s.text() == "hello wor" && s.committed().empty();
    s.apply(com, "Hello world.");
    bool commitOk = s.committed() == "Hello world." && s.partial().empty();
    s.apply(part, "How are");
    CHECK("test_partial_then_commit_text",
          partialOk && commitOk && s.text() == "Hello world. How are");
}

static void test_commit_of_empty_text_adds_no_space() {
    StreamSession s("", "");
    StepPlan com; com.kind = StepKind::Commit;
    s.apply(com, "One.");
    s.apply(com, "   ");
    s.apply(com, "[BLANK_AUDIO]");
    s.apply(com, "Two.");
    CHECK("test_commit_of_empty_text_adds_no_space", s.committed() == "One. Two.");
}

static void test_idle_changes_nothing() {
    StreamSession s("", "");
    s.appendPcm16(pcm16({1, 2}));
    StepPlan part; part.kind = StepKind::Partial;
    s.apply(part, "x");
    StepPlan idle;
    idle.consume = 2;  // ignored for Idle
    s.apply(idle, "ignored");
    CHECK("test_idle_changes_nothing", s.partial() == "x" && s.audio().size() == 2);
}

static void test_drop_keeps_partial() {
    StreamSession s("", "");
    StepPlan part; part.kind = StepKind::Partial;
    s.apply(part, "still here");
    StepPlan d; d.kind = StepKind::Drop;
    s.apply(d, "ignored");
    CHECK("test_drop_keeps_partial", s.partial() == "still here");
}

static void test_committed_text_is_capped_keeping_newest() {
    StreamSession s("", "");
    StepPlan com; com.kind = StepKind::Commit;
    std::string chunk(1000, 'a');
    for (size_t i = 0; i < kMaxStreamTextBytes / 1000 + 10; i++) s.apply(com, chunk);
    s.apply(com, "THE END");
    const std::string &c = s.committed();
    CHECK("test_committed_text_is_capped_keeping_newest",
          c.size() <= kMaxStreamTextBytes && c.size() > kMaxStreamTextBytes / 2 &&
          c.compare(c.size() - 7, 7, "THE END") == 0);
}

// ── decodePrompt ────────────────────────────────────────────────────────────

static void test_prompt_vocabulary_only() {
    StreamSession s("", "Tetra, Bun, Solid");
    CHECK("test_prompt_vocabulary_only", s.decodePrompt() == "Tetra, Bun, Solid");
}

static void test_prompt_empty() {
    StreamSession s("", "");
    CHECK("test_prompt_empty", s.decodePrompt().empty());
}

static void test_prompt_adds_committed_context() {
    StreamSession s("", "Tetra");
    StepPlan com; com.kind = StepKind::Commit;
    s.apply(com, "Open the file tree.");
    CHECK("test_prompt_adds_committed_context", s.decodePrompt() == "Tetra Open the file tree.");
}

static void test_prompt_context_is_tail_only() {
    StreamSession s("", "");
    StepPlan com; com.kind = StepKind::Commit;
    for (int i = 0; i < 200; i++) s.apply(com, "word");
    s.apply(com, "last");
    std::string p = s.decodePrompt();
    CHECK("test_prompt_context_is_tail_only",
          p.size() <= kPromptContextBytes && p.compare(p.size() - 4, 4, "last") == 0 && p[0] != ' ');
}

static void test_prompt_stays_within_limit() {
    StreamSession s("", std::string(5000, 'v'));
    StepPlan com; com.kind = StepKind::Commit;
    for (int i = 0; i < 200; i++) s.apply(com, "context");
    std::string p = s.decodePrompt();
    CHECK("test_prompt_stays_within_limit",
          p.size() <= kMaxPromptBytes && p[0] == 'v' && p.compare(p.size() - 7, 7, "context") == 0);
}

// ── stateJson ───────────────────────────────────────────────────────────────

static void test_state_json_shape() {
    StreamSession s("", "");
    s.appendPcm16(std::string(kStreamSampleRate * 2 * 3 / 2, '\0'));  // 1.5 s
    StepPlan com; com.kind = StepKind::Commit;
    StepPlan part; part.kind = StepKind::Partial;
    s.apply(com, "Say \"hi\".");
    s.apply(part, "then");
    std::string j = s.stateJson("abc", false);
    CHECK("test_state_json_shape",
          j == "{\"id\":\"abc\",\"text\":\"Say \\\"hi\\\". then\",\"committed\":\"Say \\\"hi\\\".\","
               "\"partial\":\"then\",\"seconds\":1.500,\"done\":false}");
}

static void test_state_json_done() {
    StreamSession s("", "");
    CHECK("test_state_json_done", s.stateJson("x", true).find("\"done\":true") != std::string::npos);
}

// ── parseStreamPath ─────────────────────────────────────────────────────────

static const std::string kId = "0123456789abcdef0123456789abcdef";

static void test_path_collection() {
    std::string id = "stale";
    bool a = parseStreamPath("/v1/audio/streams", id) == StreamRoute::Collection && id.empty();
    bool b = parseStreamPath("/v1/audio/streams/", id) == StreamRoute::Collection;
    CHECK("test_path_collection", a && b);
}

static void test_path_session_routes() {
    std::string a, b, c;
    CHECK("test_path_session_routes",
          parseStreamPath("/v1/audio/streams/" + kId, a) == StreamRoute::Session && a == kId &&
          parseStreamPath("/v1/audio/streams/" + kId + "/audio", b) == StreamRoute::Audio && b == kId &&
          parseStreamPath("/v1/audio/streams/" + kId + "/end", c) == StreamRoute::End && c == kId);
}

static void test_path_rejects_bad_ids() {
    std::string id;
    bool shortId = parseStreamPath("/v1/audio/streams/" + kId.substr(1), id) == StreamRoute::None;
    bool upper = parseStreamPath("/v1/audio/streams/0123456789ABCDEF0123456789abcdef", id) == StreamRoute::None;
    bool longId = parseStreamPath("/v1/audio/streams/" + kId + "0", id) == StreamRoute::None;
    bool dots = parseStreamPath("/v1/audio/streams/../../../../../../etc/passwd/xxxxxx", id) == StreamRoute::None;
    CHECK("test_path_rejects_bad_ids", shortId && upper && longId && dots && id.empty());
}

static void test_path_rejects_unknown_actions_and_prefixes() {
    std::string id;
    bool action = parseStreamPath("/v1/audio/streams/" + kId + "/audio/", id) == StreamRoute::None;
    bool other = parseStreamPath("/v1/audio/streamsx", id) == StreamRoute::None;
    bool transcriptions = parseStreamPath("/v1/audio/transcriptions", id) == StreamRoute::None;
    bool empty = parseStreamPath("", id) == StreamRoute::None;
    CHECK("test_path_rejects_unknown_actions_and_prefixes", action && other && transcriptions && empty);
}

// ── utf8Tail ────────────────────────────────────────────────────────────────

static void test_tail_short_string_unchanged() {
    CHECK("test_tail_short_string_unchanged", utf8Tail("abc", 3) == "abc" && utf8Tail("", 0).empty());
}

static void test_tail_zero_bytes_is_empty() {
    CHECK("test_tail_zero_bytes_is_empty", utf8Tail("abc", 0).empty());
}

static void test_tail_does_not_split_characters() {
    std::string s = "ab\xC3\xA9\xE2\x82\xAC";  // "abé€"
    std::string t = utf8Tail(s, 4);              // would start inside é
    CHECK("test_tail_does_not_split_characters", t == "\xE2\x82\xAC");
}

static void test_tail_prefers_word_boundary() {
    CHECK("test_tail_prefers_word_boundary", utf8Tail("hello brave new world", 12) == "new world");
}

// ── Whole recording (serve --live-model) ────────────────────────────────────

static void test_recording_off_by_default() {
    StreamSession s("", "");
    s.appendPcm16(pcm16({1, 2, 3}));
    CHECK("test_recording_off_by_default", !s.hasRecording() && s.recording().empty());
}

static void test_recording_empty_until_audio() {
    StreamSession s("", "");
    s.keepRecording();
    CHECK("test_recording_empty_until_audio", !s.hasRecording());
}

static void test_recording_keeps_every_sample_across_drops() {
    StreamSession s("", "");
    s.keepRecording();
    s.appendPcm16(pcm16({16384, -16384}));
    StepPlan drop;
    drop.kind = StepKind::Drop;
    drop.consume = 2;
    s.apply(drop, "");
    s.appendPcm16(pcm16({8192}));
    std::vector<float> r = s.recording();
    CHECK("test_recording_keeps_every_sample_across_drops",
          s.hasRecording() && s.audio().size() == 1 && r.size() == 3 && near(r[0], 0.5f) &&
              near(r[1], -0.5f) && near(r[2], 0.25f));
}

static void test_recording_joins_odd_bytes() {
    StreamSession s("", "");
    s.keepRecording();
    std::string bytes = pcm16({-32768, 32767});
    s.appendPcm16(bytes.substr(0, 1));
    s.appendPcm16(bytes.substr(1));
    std::vector<float> r = s.recording();
    CHECK("test_recording_joins_odd_bytes",
          r.size() == 2 && near(r[0], -1.0f) && near(r[1], 32767.0f / 32768.0f));
}

static void test_recording_refused_append_keeps_nothing() {
    StreamSession s("", "");
    s.keepRecording();
    bool ok = s.appendPcm16(std::string((kMaxPendingSamples + 1) * 2, '\0'));
    CHECK("test_recording_refused_append_keeps_nothing", !ok && !s.hasRecording());
}

static void test_recording_exactly_at_limit_is_kept() {
    StreamSession s("", "");
    s.keepRecording();
    const std::string chunk(kMaxPendingSamples * 2, '\0');
    StepPlan drop;
    drop.kind = StepKind::Drop;
    drop.consume = kMaxPendingSamples;
    for (size_t held = 0; held < kMaxRecordingSamples; held += kMaxPendingSamples) {
        s.appendPcm16(chunk);
        s.apply(drop, "");
    }
    CHECK("test_recording_exactly_at_limit_is_kept",
          s.hasRecording() && s.recording().size() == kMaxRecordingSamples);
}

static void test_recording_one_over_limit_is_dropped() {
    StreamSession s("", "");
    s.keepRecording();
    const std::string chunk(kMaxPendingSamples * 2, '\0');
    StepPlan drop;
    drop.kind = StepKind::Drop;
    drop.consume = kMaxPendingSamples;
    for (size_t held = 0; held < kMaxRecordingSamples; held += kMaxPendingSamples) {
        s.appendPcm16(chunk);
        s.apply(drop, "");
    }
    bool ok = s.appendPcm16(pcm16({1}));
    s.appendPcm16(pcm16({2}));
    CHECK("test_recording_one_over_limit_is_dropped",
          ok && !s.hasRecording() && s.recording().empty() && s.audio().size() == 2);
}

static void test_finish_replaces_text_and_drops_audio() {
    StreamSession s("", "");
    s.appendPcm16(pcm16({1, 2, 3}));
    StepPlan commit;
    commit.kind = StepKind::Commit;
    commit.end = 1;
    commit.consume = 1;
    s.apply(commit, "live words");
    StepPlan partial;
    partial.kind = StepKind::Partial;
    s.apply(partial, "more");
    s.finish("  Accurate   words. ");
    CHECK("test_finish_replaces_text_and_drops_audio",
          s.committed() == "Accurate words." && s.partial().empty() && s.audio().empty() &&
              s.text() == "Accurate words." && !s.wantsStep());
}

static void test_finish_empty_clears_text() {
    StreamSession s("", "");
    StepPlan commit;
    commit.kind = StepKind::Commit;
    s.apply(commit, "live words");
    s.finish("");
    CHECK("test_finish_empty_clears_text", s.committed().empty() && s.text().empty());
}

static void test_finish_caps_text_keeping_newest() {
    StreamSession s("", "");
    std::string big(kMaxStreamTextBytes + 100, 'a');
    big += " end";
    s.finish(big);
    CHECK("test_finish_caps_text_keeping_newest",
          s.committed().size() <= kMaxStreamTextBytes &&
              s.committed().compare(s.committed().size() - 4, 4, " end") == 0);
}

static void test_prompt_accessor_has_no_context() {
    StreamSession s("", "Tetra, harness");
    StepPlan commit;
    commit.kind = StepKind::Commit;
    s.apply(commit, "said before");
    CHECK("test_prompt_accessor_has_no_context",
          s.prompt() == "Tetra, harness" && s.decodePrompt() != s.prompt());
}

int main() {
    std::printf("=== serve stream tests ===\n");
    test_plan_zero_samples_is_idle();
    test_plan_zero_samples_final_is_idle();
    test_plan_short_silence_is_idle();
    test_plan_long_silence_drops_keeping_lead_in();
    test_plan_silence_final_drops_all();
    test_plan_missing_probabilities_count_as_silence();
    test_plan_threshold_is_inclusive();
    test_plan_nan_probability_is_silence();
    test_plan_speaking_is_partial_from_padded_start();
    test_plan_speech_at_start_begins_at_zero();
    test_plan_pause_commits_with_pad();
    test_plan_pause_one_sample_short_stays_partial();
    test_plan_pause_exact_commits();
    test_plan_final_commits_everything();
    test_plan_partial_window_at_end_is_clamped();
    test_plan_long_utterance_cuts_in_last_silence();
    test_plan_long_utterance_ignores_short_gaps();
    test_plan_long_utterance_without_gaps_hard_cuts();
    test_plan_long_utterance_hard_cut_counts_from_begin();
    test_plan_one_window_below_max_is_partial();
    test_energy_null_is_empty();
    test_energy_zero_count_is_empty();
    test_energy_windows_and_levels();
    test_energy_quiet_is_silence();
    test_energy_ignores_nan_and_inf();
    test_append_empty_is_noop();
    test_append_converts_little_endian();
    test_append_odd_byte_carries_over();
    test_append_single_bytes_one_at_a_time();
    test_append_refuses_over_limit();
    test_append_refused_counts_nothing();
    test_received_seconds_counts_dropped_audio();
    test_wants_step_after_enough_new_audio();
    test_commit_shifts_stepped_mark();
    test_consume_more_than_held_is_clamped();
    test_consume_keeps_newer_audio_in_order();
    test_partial_then_commit_text();
    test_commit_of_empty_text_adds_no_space();
    test_idle_changes_nothing();
    test_drop_keeps_partial();
    test_committed_text_is_capped_keeping_newest();
    test_prompt_vocabulary_only();
    test_prompt_empty();
    test_prompt_adds_committed_context();
    test_prompt_context_is_tail_only();
    test_prompt_stays_within_limit();
    test_state_json_shape();
    test_state_json_done();
    test_path_collection();
    test_path_session_routes();
    test_path_rejects_bad_ids();
    test_path_rejects_unknown_actions_and_prefixes();
    test_tail_short_string_unchanged();
    test_tail_zero_bytes_is_empty();
    test_tail_does_not_split_characters();
    test_tail_prefers_word_boundary();
    test_recording_off_by_default();
    test_recording_empty_until_audio();
    test_recording_keeps_every_sample_across_drops();
    test_recording_joins_odd_bytes();
    test_recording_refused_append_keeps_nothing();
    test_recording_exactly_at_limit_is_kept();
    test_recording_one_over_limit_is_dropped();
    test_finish_replaces_text_and_drops_audio();
    test_finish_empty_clears_text();
    test_finish_caps_text_keeping_newest();
    test_prompt_accessor_has_no_context();
    std::printf("\n%d passed, %d failed\n", gPass, gFail);
    return gFail == 0 ? 0 : 1;
}
