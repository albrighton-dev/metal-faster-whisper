// cli/mw_cli_common.h — helpers shared by `metalwhisper` and `metalwhisper serve`.
// Manual retain/release (-fno-objc-arc)

#pragma once

#import <Foundation/Foundation.h>
#import "MWTranscriber.h"

NS_ASSUME_NONNULL_BEGIN

/// Parses --compute-type (float32, f16, int8_float16, ...). Unknown values
/// give MWComputeTypeDefault, as the CLI always has.
MWComputeType MWCLIParseComputeType(const char *str);

/// The Silero VAD model: the framework bundle's copy, else a Homebrew or
/// /usr/local install. nil if none is found.
NSString *_Nullable MWCLIFindVadModel(void);

/// Resolves --model (alias, Hugging Face repo ID or local path) to a local
/// directory, downloading it if needed. With `verbose`, download progress
/// goes to stderr. Returns nil and sets *error on failure.
NSString *_Nullable MWCLIResolveModel(NSString *model, BOOL verbose, NSError **error);

NS_ASSUME_NONNULL_END
