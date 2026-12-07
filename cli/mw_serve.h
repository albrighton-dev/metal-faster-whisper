// cli/mw_serve.h — `metalwhisper serve`: an OpenAI-compatible transcription server.

#pragma once

/// Runs `metalwhisper serve`. `argv[0]` is "serve". Returns the exit code;
/// on success it serves until SIGINT or SIGTERM and does not return.
int MWRunServe(int argc, const char *argv[]);
