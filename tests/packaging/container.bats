#!/usr/bin/env bats
# ABOUTME: End-to-end test of packaging/Containerfile: builds the image and runs the command in it as a normal user.
# ABOUTME: If the machine has an NVIDIA GPU that containers can use, it also converts a video.

# run_image ARGUMENT... — the command of the image, as the README shows it
run_image() {
    podman run --rm --userns=keep-id --user "$(id -u):$(id -g)" "$@"
}

setup_file() {
    local root
    root="$(cd "$BATS_TEST_DIRNAME/../.." && pwd)"
    VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/pyproject.toml" | head -n 1)"
    IMAGE="localhost/vsr-converter-test:$$"
    export VERSION IMAGE
    podman build --quiet --file "$root/packaging/Containerfile" --tag "$IMAGE" "$root"
}

teardown_file() {
    podman rmi --force "$IMAGE" >/dev/null
}

@test "the image runs the command" {
    run run_image "$IMAGE" --version
    echo "$output"
    [ "$status" -eq 0 ]
    [ "$output" = "vsr-converter $VERSION" ]
}

@test "without options, the image does not run as root" {
    run podman run --rm --entrypoint id "$IMAGE" -u
    echo "$output"
    [ "$status" -eq 0 ]
    [ "$output" -ne 0 ]
}

@test "the modules and the CUDA compiler load, and the package of NVIDIA is there" {
    run run_image --entrypoint /opt/vsr-converter/bin/python "$IMAGE" -c \
        'import av, cupy; from cuda.pathfinder import find_nvidia_header_directory as headers, load_nvidia_dynamic_lib as load; from importlib.util import find_spec; load("nvrtc"); assert headers("cudart"); print(find_spec("nvvfx").name)'
    echo "$output"
    [ "$status" -eq 0 ]
    [ "$output" = nvvfx ]
}

@test "the image converts a video on the GPU" {
    [ -e /etc/cdi/nvidia.yaml ] || [ -e /var/run/cdi/nvidia.yaml ] || skip "no NVIDIA GPU for containers"
    ffmpeg -loglevel error -f lavfi -i testsrc2=size=320x180:rate=24:duration=1 -pix_fmt yuv420p \
        "$BATS_TEST_TMPDIR/in.mkv"
    run run_image --device nvidia.com/gpu=all --volume "$BATS_TEST_TMPDIR:/work:z" "$IMAGE" convert in.mkv out.mkv
    echo "$output"
    [ "$status" -eq 0 ]
    [ "$(stat -c %u "$BATS_TEST_TMPDIR/out.mkv")" -eq "$(id -u)" ]
    run ffprobe -v error -select_streams v -show_entries stream=height -of csv=p=0 "$BATS_TEST_TMPDIR/out.mkv"
    [ "$output" -gt 180 ]
}
