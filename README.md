<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img src="assets/logo.svg" alt="Logo of vsr-converter" width="160">
</p>

<h1 align="center">vsr-converter</h1>

<p align="center">Convert video on Linux with the AI effects of NVIDIA RTX graphics cards.</p>
<!-- markdownlint-enable MD033 MD041 -->

- **VSR** (Video Super Resolution) enlarges video 2, 3 or 4 times, or removes noise and blur.
- **Frame generation** increases the frame rate, for example from 24 to 60 fps.
- **TrueHDR** converts SDR video to HDR10.
- The output is HEVC, H.264 or AV1. Audio, subtitles, chapters and tags stay the same.

## Requirements

- Linux on x86-64 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA RTX 20 or newer. Frame generation needs an RTX 40 or newer.
- An NVIDIA driver, version 570.190, 580.82, 590.44 or newer

The tests ran on one card only, an RTX 4060 Laptop with 8 GB of memory.

## Install

```sh
uv tool install git+https://github.com/v1-p0/vsr-converter
```

With Nix or in a container, see the [guide](docs/guide.md#install-with-nix).

The download is about 620 MB. Most of it is the proprietary `nvidia-vfx` package, which comes from NVIDIA.
This repository does not contain any part of it.

## Use

```sh
vsr-converter convert input.mkv output.mkv
vsr-converter batch input-folder output-folder --recursive
```

Without options, the picture becomes two times larger.

| Goal                           | Options                             |
| ------------------------------ | ----------------------------------- |
| Best quality                   | `--profile quality`                 |
| 4K, 60 fps and HDR from 1080p  | `--fps 60 --hdr`                    |
| HDR only                       | `--profile hdr`                     |
| Higher frame rate only         | `--quality none --scale 1 --fps 2x` |
| Remove noise and keep the size | `--profile restore`                 |
| Smaller file                   | `--cq 26`                           |
| AV1 or H.264                   | `--codec av1`, `--codec h264`       |
| Full colour detail             | `--chroma 444`                      |

Run `vsr-converter convert --help` to see all options.
Use `.mkv` for the output if the source has text subtitles or attachments.

## More information

- [Guide](docs/guide.md): source video, output formats, folders, profiles, HDR, 8K and limits
- [Development](docs/development.md) and [contributions](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md): the changes of each version
- [Security](SECURITY.md): how to report a problem

## Disclaimer

AI tools helped to develop this project.

The license is [MIT](LICENSE). It does not apply to the dependencies, which have their own licenses.

This project is not affiliated with NVIDIA. NVIDIA and RTX are trademarks of NVIDIA Corporation.
