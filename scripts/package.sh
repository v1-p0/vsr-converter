#!/usr/bin/env bash
# ABOUTME: Builds the wheel of vsr-converter and a tar archive with the wheel and its locked
# ABOUTME: requirements, into dist/. The AUR package installs from the archive.

set -euo pipefail

UV_IMAGE="ghcr.io/astral-sh/uv:0.14.0-python3.14-trixie-slim@sha256:e77ac878fd4efce2e1def4c187ce5c96b81ad57ef7a744adb29e668650479e02"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dist="${VSR_CONVERTER_DIST:-$root/dist}"
version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/pyproject.toml" | head -n 1)"

# The files do not contain the dependencies. The license of nvidia-vfx does
# not clearly permit a copy in a public release, so users get it from NVIDIA.
name="vsr-converter-$version-linux-x86_64"
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
mkdir -p "$dist" "$staging/$name"

container="$(buildah from --quiet "$UV_IMAGE")"
trap 'buildah rm "$container" >/dev/null; rm -rf "$staging"' EXIT

# in_uv_image COMMAND...
# Runs COMMAND with the sources at /work and the content of the archive at /out.
in_uv_image() {
    buildah run -v "$root:/work:ro,z" -v "$staging/$name:/out:z" --workingdir /work "$container" -- "$@"
}

in_uv_image uv build --quiet --wheel --no-create-gitignore --out-dir /out
# The hashes make sure that an install gets the files that the tests used.
in_uv_image uv export --quiet --frozen --no-dev --no-emit-project --output-file /out/requirements.txt

install -m 644 "$staging/$name"/*.whl "$dist/"
install -m 644 "$root/LICENSE" "$root/README.md" "$staging/$name/"
tar -czf "$dist/$name.tar.gz" -C "$staging" --owner=0 --group=0 --numeric-owner "$name"
