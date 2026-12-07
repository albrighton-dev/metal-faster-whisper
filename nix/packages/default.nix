# `nix build` / `nix run` build the metalwhisper CLI.
{ perSystem, ... }:
perSystem.self.metalwhisper
