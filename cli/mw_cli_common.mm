// cli/mw_cli_common.mm — see mw_cli_common.h.
// Manual retain/release (-fno-objc-arc)

#import "mw_cli_common.h"
#import "MWModelManager.h"

#include <cstdio>

MWComputeType MWCLIParseComputeType(const char *str) {
    NSString *s = [[NSString stringWithUTF8String:str] lowercaseString];
    if ([s isEqualToString:@"float32"] || [s isEqualToString:@"f32"]) {
        return MWComputeTypeFloat32;
    } else if ([s isEqualToString:@"float16"] || [s isEqualToString:@"f16"]) {
        return MWComputeTypeFloat16;
    } else if ([s isEqualToString:@"int8"]) {
        return MWComputeTypeInt8;
    } else if ([s isEqualToString:@"int8_float16"] || [s isEqualToString:@"int8_f16"]) {
        return MWComputeTypeInt8Float16;
    } else if ([s isEqualToString:@"int8_float32"] || [s isEqualToString:@"int8_f32"]) {
        return MWComputeTypeInt8Float32;
    }
    return MWComputeTypeDefault;
}

NSString *MWCLIFindVadModel(void) {
    NSBundle *fwBundle = [NSBundle bundleForClass:[MWTranscriber class]];
    NSString *fwVadPath = [fwBundle pathForResource:@"silero_vad_v6" ofType:@"onnx"];
    if (fwVadPath) return fwVadPath;

    // Installed beside the binary: <prefix>/bin/metalwhisper ->
    // <prefix>/share/metalwhisper/models (CMake install, Nix package).
    NSString *exe = [[[NSBundle mainBundle] executablePath] stringByResolvingSymlinksInPath];
    if (exe) {
        NSString *prefix = [[exe stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
        NSString *besideBinary =
            [prefix stringByAppendingPathComponent:@"share/metalwhisper/models/silero_vad_v6.onnx"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:besideBinary]) return besideBinary;
    }

    NSArray *candidates = @[
        @"/opt/homebrew/opt/metalwhisper/share/metalwhisper/models/silero_vad_v6.onnx",
        @"/opt/homebrew/share/metalwhisper/models/silero_vad_v6.onnx",
        @"/usr/local/share/metalwhisper/models/silero_vad_v6.onnx",
    ];
    for (NSString *candidate in candidates) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:candidate]) return candidate;
    }
    return nil;
}

NSString *MWCLIResolveModel(NSString *model, BOOL verbose, NSError **error) {
    MWModelManager *mgr = [MWModelManager shared];
    MWDownloadProgressBlock progressBlock = nil;
    if (verbose) {
        progressBlock = ^(int64_t bytesDownloaded, int64_t totalBytes, NSString *fileName) {
            if (totalBytes > 0) {
                double pct = (double)bytesDownloaded / (double)totalBytes * 100.0;
                fprintf(stderr, "\rDownloading %s: %.1f%% (%.1f / %.1f MB)",
                        [fileName UTF8String], pct,
                        (double)bytesDownloaded / (1024.0 * 1024.0),
                        (double)totalBytes / (1024.0 * 1024.0));
            } else {
                fprintf(stderr, "\rDownloading %s: %.1f MB",
                        [fileName UTF8String],
                        (double)bytesDownloaded / (1024.0 * 1024.0));
            }
        };
    }
    NSString *resolved = [mgr resolveModel:model progress:progressBlock error:error];
    if (resolved && verbose && ![resolved isEqualToString:model]) {
        fprintf(stderr, "\nModel resolved to: %s\n", [resolved UTF8String]);
    }
    return resolved;
}
