# ABOUTME: Nix package of vsr-converter: a virtual environment with the wheels that uv.lock pins.
# ABOUTME: Each machine downloads nvidia-vfx from NVIDIA, because its license does not permit a copy in a public cache.

{
  lib,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  makeWrapper,
  python314,
  uv,
  zlib,
}:
let
  root = ../..;
  project = (lib.importTOML (root + "/pyproject.toml")).project;
  locked = lib.listToAttrs (
    map (package: lib.nameValuePair package.name package) (lib.importTOML (root + "/uv.lock")).package
  );

  # The tool and everything below it. This ignores the markers, so it can have
  # more packages than uv installs, never fewer.
  dependencies =
    let
      # One entry for the package itself, and one for each extra that the dependency asks for.
      entries =
        dependency:
        map (extra: {
          key = "${dependency.name}[${extra}]";
          inherit (dependency) name;
          inherit extra;
        }) ([ "" ] ++ dependency.extra or [ ]);
      below =
        { name, extra, ... }:
        if extra == "" then
          locked.${name}.dependencies or [ ]
        else
          locked.${name}.optional-dependencies.${extra} or [ ];
      closure = lib.genericClosure {
        startSet = entries { inherit (project) name; };
        operator = item: lib.concatMap entries (below item);
      };
    in
    map (item: locked.${item.name}) (lib.filter (item: item.extra == "") closure);

  # uv selects the best of these for its Python. A source archive is no option, because every
  # dependency has a wheel for Linux.
  isUsable =
    wheel:
    let
      name = baseNameOf wheel.url;
    in
    lib.hasSuffix "-none-any.whl" name
    || (
      builtins.match ".*-(cp314-cp314|cp3[0-9]-abi3|cp31[0-4]-abi3|py3-none)-.*" name != null
      && builtins.match ".*manylinux[^-]*_${stdenv.hostPlatform.parsed.cpu.name}\\.whl" name != null
    );
  wheels = map (
    wheel:
    fetchurl {
      inherit (wheel) url hash;
    }
  ) (lib.concatMap (package: lib.filter isUsable (package.wheels or [ ])) dependencies);

  # The build backend comes from nixpkgs, because uv.lock does not have it.
  builder = python314.withPackages (packages: [ packages.uv-build ]);
in
stdenv.mkDerivation {
  pname = project.name;
  inherit (project) version;

  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (root + "/LICENSE")
      (root + "/README.md")
      (root + "/pyproject.toml")
      (root + "/src")
    ];
  };

  nativeBuildInputs = [
    autoPatchelfHook
    makeWrapper
    uv
  ];
  buildInputs = [
    stdenv.cc.cc.lib
    zlib
  ];

  # libcuda comes with the driver. CuPy has modules for more CUDA libraries, which the tool does not use.
  # A different library that is missing stops the build.
  autoPatchelfIgnoreMissingDeps = [
    "libcuda.so.1"
    "libcufft.so.12"
    "libcutensor.so.2"
    "libcutensorMg.so.2"
    "libnccl.so.2"
  ];

  # nixpkgs can have another version of uv_build than the project asks for.
  postPatch = ''
    sed -i 's/^requires = \["uv_build.*"\]$/requires = ["uv_build"]/' pyproject.toml
    grep -qxF 'requires = ["uv_build"]' pyproject.toml
  '';

  buildPhase = ''
    runHook preBuild
    mkdir wheels
    ${lib.concatMapStringsSep "\n" (wheel: "ln -s ${wheel} wheels/${wheel.name}") wheels}
    export UV_CACHE_DIR="$TMPDIR/uv"
    PATH="${builder}/bin:$PATH" uv build --wheel --offline --no-build-isolation --python ${builder}/bin/python3 --out-dir wheels
    runHook postBuild
  '';

  # The libraries of the driver are in /run/opengl-driver/lib on NixOS.
  installPhase = ''
    runHook preInstall
    environment="$out/libexec/vsr-converter"
    ${python314}/bin/python3 -m venv --without-pip "$environment"
    uv pip install --python "$environment/bin/python3" --offline --no-index --no-config \
      --find-links wheels --link-mode copy --compile-bytecode "${project.name}==${project.version}"
    makeWrapper "$environment/bin/vsr-converter" "$out/bin/vsr-converter" \
      --suffix LD_LIBRARY_PATH : /run/opengl-driver/lib
    install -D -m 644 LICENSE -t "$out/share/licenses/vsr-converter"
    runHook postInstall
  '';

  # The wheels are stripped, and strip can damage their libraries.
  dontStrip = true;

  meta = {
    inherit (project) description;
    homepage = "https://github.com/v1-p0/vsr-converter";
    # The tool has the MIT license, and nvidia-vfx has the license of NVIDIA.
    license = [
      lib.licenses.mit
      lib.licenses.unfree
    ];
    mainProgram = "vsr-converter";
    platforms = [ "x86_64-linux" ];
    sourceProvenance = [
      lib.sourceTypes.fromSource
      lib.sourceTypes.binaryNativeCode
    ];
    hydraPlatforms = [ ];
  };
}
