# tests/test_serve_http.cpp and tests/test_serve_stream.cpp: the plain C++
# HTTP/multipart parsing and live-stream segmenting behind `metalwhisper
# serve`. No model, no GPU, so they run on every system.
{ pkgs, ... }:
let
  inherit (pkgs) lib;
  root = ../..;
in
pkgs.stdenv.mkDerivation {
  name = "metalwhisper-serve-http-tests";

  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (root + "/cli/serve")
      (root + "/tests/test_serve_http.cpp")
      (root + "/tests/test_serve_stream.cpp")
    ];
  };

  buildPhase = ''
    runHook preBuild
    $CXX -std=c++17 -Wall -Wextra -Werror -O1 -I cli/serve \
      tests/test_serve_http.cpp cli/serve/MWServeHTTP.cpp -o test_serve_http
    $CXX -std=c++17 -Wall -Wextra -Werror -O1 -I cli/serve \
      tests/test_serve_stream.cpp cli/serve/MWStreamSession.cpp cli/serve/MWServeHTTP.cpp \
      -o test_serve_stream
    runHook postBuild
  '';

  doCheck = true;
  checkPhase = ''
    runHook preCheck
    ./test_serve_http
    ./test_serve_stream
    runHook postCheck
  '';

  installPhase = ''
    touch $out
  '';
}
