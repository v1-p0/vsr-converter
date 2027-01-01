#!/usr/bin/env bats
# ABOUTME: End-to-end test of the release files: the wheel and the AUR package are installed in clean
# ABOUTME: containers and must run. No conversion runs, because the containers have no NVIDIA GPU.

UV_IMAGE="ghcr.io/astral-sh/uv:0.14.0-trixie-slim@sha256:0b87012c8205662b20c0bd21ac93d06455e7b1d44a2c9a07ff41c02c397ce7c8"
ARCH_IMAGE="docker.io/library/archlinux:latest@sha256:2ae190ae22928877ca9c8c3b6f4843db3462597fea2c376958402e05715f731c"

setup_file() {
    local root
    root="$(cd "$BATS_TEST_DIRNAME/../.." && pwd)"
    export DIST="${VSR_CONVERTER_DIST:-$root/dist}"
    VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/pyproject.toml" | head -n 1)"
    export VERSION
    export AUR="$root/packaging/aur/vsr-converter-bin"
}

# Run a command in a fresh working container of the image, with $DIST mounted
# at /dist and the AUR recipe at /aur, then remove the container.
run_in() {
    local image="$1" command="$2" container status=0
    # --quiet keeps the image pull progress out of the captured output.
    container="$(buildah from --quiet "$image")"
    buildah run -v "$DIST:/dist:ro,z" -v "$AUR:/aur:ro,z" "$container" -- bash -euo pipefail -c "$command" || status=$?
    buildah rm "$container" >/dev/null
    return "$status"
}

# Commands that run the installed tool. The last one loads the compiled
# modules of the dependencies and the CUDA compiler, which --version and --help do not need.
checks() {
    echo "
        vsr-converter --version
        vsr-converter --help | head -n 1
        status=0
        vsr-converter convert --codec wrong in.mkv out.mkv 2>/tmp/error || status=\$?
        echo \"status \$status\"
        grep -o \"invalid choice: 'wrong'\" /tmp/error
        '$1' -c 'import av, cupy; from cuda.pathfinder import find_nvidia_header_directory as headers, load_nvidia_dynamic_lib as load; from importlib.util import find_spec; load(\"nvrtc\"); assert headers(\"cudart\"); print(find_spec(\"nvvfx\").name)'"
}

# The output of the commands of checks()
assert_checks() {
    echo "$output"
    [ "$status" -eq 0 ]
    [ "${lines[0]}" = "vsr-converter $VERSION" ]
    [[ "${lines[1]}" == "usage: vsr-converter "* ]]
    [ "${lines[2]}" = "status 2" ]
    [ "${lines[3]}" = "invalid choice: 'wrong'" ]
    [ "${lines[4]}" = nvvfx ]
    [ "${#lines[@]}" -eq 5 ]
}

@test "the wheel installs with uv on Debian 13 without Python and runs" {
    run run_in "$UV_IMAGE" "
        uv tool install --index https://pypi.nvidia.com /dist/vsr_converter-$VERSION-py3-none-any.whl \
            >/tmp/log 2>&1 || { cat /tmp/log; exit 1; }
        export PATH=\"/root/.local/bin:\$PATH\"
        $(checks /root/.local/share/uv/tools/vsr-converter/bin/python)"
    assert_checks
}

@test "the AUR package builds and runs on Arch Linux" {
    # makepkg uses the archive beside the PKGBUILD and does not download it.
    # The package is not compressed, because that only makes the test slower.
    run run_in "$ARCH_IMAGE" "
        {
            pacman -Syu --noconfirm --needed base-devel
            useradd --create-home builder
            echo 'builder ALL=(ALL) NOPASSWD: ALL' >/etc/sudoers.d/builder
            install -d -o builder /build
            install -o builder -m 644 /aur/PKGBUILD /dist/vsr-converter-$VERSION-linux-x86_64.tar.gz /build
            cd /build
            runuser -u builder -- env PKGEXT=.pkg.tar makepkg --syncdeps --install --noconfirm
        } >/tmp/log 2>&1 || { cat /tmp/log; exit 1; }
        ! grep 'reference to' /tmp/log || exit 1
        cd /
        rm -rf /build
        test -s /usr/share/licenses/vsr-converter-bin/LICENSE
        $(checks /usr/lib/vsr-converter/bin/python)"
    assert_checks
}

@test "the .SRCINFO of the AUR package is up to date" {
    # The release job pushes both files and does not run makepkg.
    run_in "$ARCH_IMAGE" "
        cp /aur/PKGBUILD /tmp
        cd /tmp
        runuser -u nobody -- makepkg --printsrcinfo >/tmp/expected
        [ \"\$(cat /aur/.SRCINFO)\" = \"\$(cat /tmp/expected)\" ]"
}
