# CTranslate2 with the Metal (MPS) backend, from vsevolod-oparin/CTranslate2-Synth:
# the prebuilt dylib from its release plus the headers at the same commit,
# laid out the way scripts/setup_dependencies.sh does it.
{ pkgs, ... }:
let
  inherit (pkgs) lib;
  version = "4.7.1";
  release = "metal-dev-0.3";

  dylib = pkgs.fetchurl {
    url = "https://github.com/vsevolod-oparin/CTranslate2-Synth/releases/download/${release}/libctranslate2.mps.${version}.dylib";
    hash = "sha256-XMekBBfqOXMtWhSaSRLToUgWsE8lWHp4Qa27+CkLwxc=";
  };

  # The commit the metal-dev-0.3 tag points at (the tag is a moving dev tag).
  source = pkgs.fetchFromGitHub {
    owner = "vsevolod-oparin";
    repo = "CTranslate2-Synth";
    rev = "33d61a8495229dd0499b43420f2b9cff4752f0b6";
    hash = "sha256-QdTun336gt15owj9fYXIiQ5JZWY0HgZzX6t77Z4KYOM=";
  };
in
pkgs.runCommand "ctranslate2-mps-${version}"
  {
    inherit version;
    meta = {
      description = "CTranslate2 with a Metal (MPS) backend, prebuilt";
      homepage = "https://github.com/vsevolod-oparin/CTranslate2-Synth";
      license = lib.licenses.mit;
      sourceProvenance = [ lib.sourceTypes.binaryNativeCode ];
      platforms = [ "aarch64-darwin" ];
    };
  }
  ''
    mkdir -p $out/lib/cmake/ctranslate2 $out/include
    install -m755 ${dylib} $out/lib/libctranslate2.mps.${version}.dylib
    # Its install name is @rpath/libctranslate2.mps.4.dylib.
    ln -s libctranslate2.mps.${version}.dylib $out/lib/libctranslate2.mps.4.dylib
    ln -s libctranslate2.mps.${version}.dylib $out/lib/libctranslate2.dylib
    # ctranslate2/ plus the half_float/ and nlohmann/ headers it includes.
    cp -R ${source}/include/. $out/include/

    cat > $out/lib/cmake/ctranslate2/ctranslate2-config.cmake <<'CMAKE'
    if(NOT TARGET CTranslate2::ctranslate2)
        add_library(CTranslate2::ctranslate2 SHARED IMPORTED)
        get_filename_component(_CT2_PREFIX "''${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
        set_target_properties(CTranslate2::ctranslate2 PROPERTIES
            IMPORTED_LOCATION "''${_CT2_PREFIX}/lib/libctranslate2.dylib"
            INTERFACE_INCLUDE_DIRECTORIES "''${_CT2_PREFIX}/include"
        )
    endif()
    CMAKE
  ''
