# `nix develop`: CMake plus the same CTranslate2 / ONNX Runtime / VAD model
# the package uses, so a plain CMake build works without
# scripts/setup_dependencies.sh:
#
#   cmake -B build $METALWHISPER_CMAKE_FLAGS && cmake --build build -j
{ pkgs, perSystem, ... }:
let
  inherit (pkgs) lib;
  onMac = pkgs.stdenv.hostPlatform.system == "aarch64-darwin";
  mw = perSystem.self.metalwhisper;
in
pkgs.mkShell {
  inputsFrom = lib.optional onMac mw;

  packages = [
    pkgs.cmake
    pkgs.ffmpeg-headless
  ];

  shellHook = lib.optionalString onMac ''
    export METALWHISPER_CMAKE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCT2_INSTALL_PREFIX=${mw.passthru.ctranslate2} -DONNXRUNTIME_DIR=${mw.passthru.onnxruntime} -DMW_VAD_MODEL=${mw.passthru.vadModel} -DMW_BUNDLE_DEPENDENCIES=OFF"
    echo "metalwhisper devshell: cmake -B build \$METALWHISPER_CMAKE_FLAGS && cmake --build build -j"
  '';
}
