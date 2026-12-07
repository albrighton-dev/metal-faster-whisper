# The MetalWhisper library and the `metalwhisper` CLI (including `serve`).
{ pkgs, perSystem, ... }:
let
  inherit (pkgs) lib;
  root = ../..;

  ctranslate2 = perSystem.self.ctranslate2-mps;

  # CMake wants one prefix with include/ and lib/.
  onnxruntime = pkgs.symlinkJoin {
    name = "onnxruntime-prefix-${pkgs.onnxruntime.version}";
    paths = [
      (lib.getLib pkgs.onnxruntime)
      (lib.getDev pkgs.onnxruntime)
    ];
  };

  # Silero VAD v6 as faster-whisper ships it (inputs input/h/c, outputs
  # speech_probs/hn/cn), which MWVoiceActivityDetector expects. The upstream
  # silero-vad file has a different interface (input/state/sr).
  vadModel = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/SYSTRAN/faster-whisper/6cb639e70786aea42b9233006ae60eaf07190bdb/faster_whisper/assets/silero_vad_v6.onnx";
    hash = "sha256-kU/ZisCnPWm6HnDJsdZqy3QO/5BQDf3gi4mpYbFopqk=";
  };

  ffmpeg = pkgs.ffmpeg-headless;
in
pkgs.stdenv.mkDerivation {
  pname = "metalwhisper";
  version = builtins.head (
    builtins.match ".*project\\(MetalWhisper[[:space:]]+VERSION ([0-9.]+)[[:space:]].*" (
      builtins.readFile (root + "/CMakeLists.txt")
    )
  );

  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (root + "/CMakeLists.txt")
      (root + "/src")
      (root + "/cli")
    ];
  };

  nativeBuildInputs = [
    pkgs.cmake
    pkgs.makeWrapper
  ];

  cmakeFlags = [
    (lib.cmakeFeature "CT2_INSTALL_PREFIX" "${ctranslate2}")
    (lib.cmakeFeature "ONNXRUNTIME_DIR" "${onnxruntime}")
    (lib.cmakeFeature "MW_VAD_MODEL" "${vadModel}")
    # Keep the dependencies in their own store paths instead of copying them.
    (lib.cmakeBool "MW_BUNDLE_DEPENDENCIES" false)
    # The Obj-C++ tests need model files; tests/test_serve_http.cpp runs as
    # the serve-http check instead.
    (lib.cmakeBool "MW_BUILD_TESTS" false)
  ];

  # AVFoundation can't read webm (what browsers record); the decoder falls back
  # to ffmpeg for it.
  postFixup = ''
    wrapProgram $out/bin/metalwhisper \
      --set-default METALWHISPER_FFMPEG ${lib.getExe ffmpeg}
  '';

  # Catches libraries the binary can't find (dyld fails before main).
  doInstallCheck = true;
  installCheckPhase = ''
    runHook preInstallCheck
    $out/bin/metalwhisper --version
    runHook postInstallCheck
  '';

  passthru = {
    inherit ctranslate2 onnxruntime vadModel;
  };

  meta = {
    description = "faster-whisper on Apple Silicon (Metal), with an OpenAI-compatible server";
    homepage = "https://github.com/vsevolod-oparin/metal-faster-whisper";
    license = lib.licenses.mit;
    mainProgram = "metalwhisper";
    platforms = [ "aarch64-darwin" ];
  };
}
