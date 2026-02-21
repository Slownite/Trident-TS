{
  description = "trident-TS: Multimodal State-Space Foundation Model (ESN + Mamba)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { 
          inherit system; 
          config.allowUnfree = true; 
        };
        
        # Libraries required for PyTorch, Vision, and Mamba Kernel compilation
        runtimeLibs = with pkgs; [ 
          stdenv.cc.cc.lib 
          zlib 
          libGL 
          glib
          ffmpeg
          # Required for Mamba/Triton compilation in the cloud
          linuxHeaders
        ];
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [ 
            uv 
            python312 
            pkg-config 
            # Founding MLE Tools: Need GCC and CUDA pathing for "gritty" kernel builds
            stdenv.cc
            cmake
            git
          ];

          shellHook = ''
            # Activate venv if it exists
            if [ -d ".venv" ]; then source .venv/bin/activate; fi
            
            # Bridge Nix libraries with RunPod host drivers
            # Added /usr/local/cuda/lib64 for standard Cloud GPU compatibility
            export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
            
            # Ensure the compiler can find C headers during 'just setup-gpu'
            export CPATH="${pkgs.linuxHeaders}/include:$CPATH"

            echo "🔱 trident-TS Dev Shell Active"
            echo "Ready for Multimodal ESN + Mamba Development"
          '';
        };
      });
}
