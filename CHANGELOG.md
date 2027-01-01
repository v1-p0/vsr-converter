# Changelog

The release workflow uses the section of a version as the release notes.

## 0.1.1

- AVI files with B-frames, such as XviD with packed B-frames, no longer stop with the error `returned 22`
- You no longer need to install the CUDA toolkit of NVIDIA. The NVIDIA graphics card and its driver are sufficient. Version 0.1.0 stopped with the error `Failure finding "libnvrtc.so.13"`.
- A Nix flake
- A `Containerfile` to build a container image

## 0.1.0

The first release of vsr-converter.

- VSR, frame generation and TrueHDR for video files on Linux
- HEVC, H.264 and AV1 output, encoded by the GPU or the CPU
- HDR10, HLG, RGB and interlaced sources
- A build attestation for each file of a release
