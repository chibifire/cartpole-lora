{
  description = "CartPole LoRA for Muse Glimmer";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      pythonWithDeps = system:
        let pkgs = import nixpkgs { inherit system; config.cudaSupport = true; };
        in pkgs.python312.withPackages (ps: with ps; [
          torch
          transformers
          safetensors
          numpy
        ]);
    in {
      devShells = forAllSystems (system:
        let pkgs = import nixpkgs { inherit system; config.cudaSupport = true; };
        in {
          default = pkgs.mkShell {
            nativeBuildInputs = with pkgs; [ git ];
            buildInputs = [ (pythonWithDeps system) pkgs.cudaPackages.cudatoolkit ];
            shellHook = ''
              export CUDA_HOME=${pkgs.cudaPackages.cudatoolkit}
              export LD_LIBRARY_PATH="${pkgs.cudaPackages.cudatoolkit}/lib:$LD_LIBRARY_PATH"
              export GLIMMER_INT4="$HOME/models/Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4"
              export GLIMMER_BF16="$HOME/models/glimmer-bf16-train"
            '';
          };
        });
    };
}
