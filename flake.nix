# ABOUTME: Nix flake for vsr-converter: the package and its overlay, with a check that runs the command.
# ABOUTME: The dependencies are the wheels that uv.lock pins. Do not push the package to a public cache.

{
  description = "vsr-converter - convert videos with NVIDIA super resolution, frame generation and TrueHDR";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/48e834d301be73d566e432864f8165bab20bed56";

  outputs =
    { self, nixpkgs, ... }:
    let
      inherit (nixpkgs) lib;
      # NVIDIA has no nvidia-vfx package for Linux on ARM.
      system = "x86_64-linux";
      # The package has an unfree license, because it contains nvidia-vfx. Nix refuses such a package
      # without this. The overlay has no such exception, so there the user decides.
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfreePredicate = package: lib.getName package == "vsr-converter";
      };
    in
    {
      packages.${system}.default = pkgs.callPackage ./packaging/nix/package.nix { };

      overlays.default = final: _prev: {
        vsr-converter = final.callPackage ./packaging/nix/package.nix { };
      };

      checks.${system}.commands =
        let
          package = self.packages.${system}.default;
        in
        # The builder has no GPU, so no conversion runs. The imports load the compiled modules.
        pkgs.runCommand "vsr-converter-commands" { } ''
          export HOME="$TMPDIR"
          [ "$(${lib.getExe package} --version)" = "vsr-converter ${package.version}" ]
          status=0
          ${lib.getExe package} convert --codec wrong in.mkv out.mkv 2>error || status=$?
          [ "$status" -eq 2 ]
          grep "invalid choice: 'wrong'" error
          ${package}/libexec/vsr-converter/bin/python3 -c \
            'import av, cupy; from cuda.pathfinder import find_nvidia_header_directory as headers, load_nvidia_dynamic_lib as load; from importlib.util import find_spec; load("nvrtc"); assert headers("cudart") and find_spec("nvvfx")'
          touch $out
        '';
    };
}
