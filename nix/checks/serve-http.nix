# tests/test_serve_http.cpp: the plain C++ HTTP/multipart parsing behind
# `metalwhisper serve`. No model, no GPU, so it runs on every system.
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
    ];
  };

  buildPhase = ''
    runHook preBuild
    $CXX -std=c++17 -Wall -Wextra -Werror -O1 -I cli/serve \
      tests/test_serve_http.cpp cli/serve/MWServeHTTP.cpp -o test_serve_http
    runHook postBuild
  '';

  doCheck = true;
  checkPhase = ''
    runHook preCheck
    ./test_serve_http
    runHook postCheck
  '';

  installPhase = ''
    touch $out
  '';
}
