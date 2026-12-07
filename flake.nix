{
  description = "MetalWhisper: faster-whisper on Apple Silicon (Metal), with an OpenAI-compatible server";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    blueprint.url = "github:numtide/blueprint";
    blueprint.inputs.nixpkgs.follows = "nixpkgs";
  };

  # Blueprint maps the files under nix/ to flake outputs: nix/packages/*.nix,
  # nix/devshell.nix and nix/checks/*.nix.
  outputs =
    inputs:
    inputs.blueprint {
      inherit inputs;
      prefix = "nix/";
    };
}
