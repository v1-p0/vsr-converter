# Guide

The [README](../README.md) shows how to install and start the tool. This guide has the details.

## How it works

For common video, all frames stay in GPU memory from decoding to encoding.
The tool copies audio, subtitles, chapters, attachments, cover art and tags without changes.
MP4 cannot hold all types of subtitles and attachments. Use `.mkv` if the source has them.

## Source video

- **HDR10 and HLG:** The output stays HDR, with the brightness metadata of the source. TrueHDR is not used on such a source.
  The tool does not keep Dolby Vision and HDR10+ data, and shows a warning. It rejects Dolby Vision video that has no normal HDR picture, for example profile 5.
- **RGB:** The output is YUV with the BT.709 matrix. Use `--chroma 444` to keep thin coloured lines, for example in screen recordings.
  The tool does not keep transparency, and shows a warning.
- **Interlaced:** The tool makes one picture from each field, so 50i becomes 50p. `--deinterlace single` makes one picture from each frame.
  `--deinterlace off` does not change the frames.

NVIDIA made VSR and frame generation for SDR video. The tool also uses them for HDR video.

## Output formats

`--encoder auto` is the default. The tool asks the installed GPU if it can encode the output. If it cannot, the tool uses the CPU and shows a warning.
`--encoder cpu` always uses the CPU. `--encoder gpu` gives an error if the GPU cannot encode the output.

This table shows what the GPU can encode, from the NVIDIA documentation:

| Codec | RTX 20 and 30              | RTX 40                     | RTX 50                                      | Largest side |
| ----- | -------------------------- | -------------------------- | ------------------------------------------- | ------------ |
| HEVC  | 4:2:0, 4:4:4, 8 and 10-bit | 4:2:0, 4:4:4, 8 and 10-bit | 4:2:0, 4:2:2, 4:4:4, 8 and 10-bit           | 8192 pixels  |
| H.264 | 4:2:0, 4:4:4, 8-bit        | 4:2:0, 4:4:4, 8-bit        | 4:2:0, 4:2:2, 8 and 10-bit, and 4:4:4 8-bit | 4096 pixels  |
| AV1   | -                          | 4:2:0, 8 and 10-bit        | 4:2:0, 8 and 10-bit                         | 8192 pixels  |

The CPU encoders are x265, x264 and SVT-AV1. x265 and x264 can encode 4:2:0, 4:2:2 and 4:4:4 with 8 and 10 bits. SVT-AV1 can encode only 4:2:0.
The CPU only encodes. The effects always need the NVIDIA card.

- `--cq` has the same range for all codecs, but the same number does not give the same quality with each codec.
- Many players cannot play 4:2:2, 4:4:4, 10-bit H.264, or pictures larger than 8192 pixels.

## Convert a folder

```sh
vsr-converter batch input-folder output-folder --recursive
```

- The tool skips a file if its output exists. Thus you can stop a batch and start it again later.
- The tool does not compare settings. If you change the profile, use `--overwrite`.
- If one file fails, the tool reports it and continues with the next file.
- The exit code is 1 if a file failed.

## Profiles

| Profile    | Effect                                 |
| ---------- | -------------------------------------- |
| `fast`     | VSR, medium quality                    |
| `balanced` | VSR, high quality (default)            |
| `quality`  | VSR, ultra quality, 10-bit             |
| `restore`  | Noise removal at the same size, 10-bit |
| `hdr`      | SDR to HDR10 at the same size          |

To change a profile or to add one, create `~/.config/vsr-converter/profiles.toml`:

```toml
[quality]
cq = 18

[tv]
quality = "ultra"
fps = "60"
hdr = true
hdr_peak = 800
```

The file [`profiles.toml`](../src/vsr_converter/profiles.toml) describes all keys. Command line options replace the values of the profile.

## HDR

Set `--hdr-peak` to the brightness of your display in nits. The default is 1000.

The tool writes the HDR10 metadata into the video stream, at each key frame.
The MKV or MP4 container has only the colour tags. A player that reads the brightness data only from the container does not find it.

The automatic tests check the metadata and the colour tags. Nobody has checked the picture on an HDR display yet.

## Frame generation at 8K

At 8K, frame generation in the normal way needs more than 8 GB of GPU memory.
If the free memory is small, the tool first tries some frames in a separate process. This takes some seconds for each file.
Then it uses the first of these methods that fits:

1. The normal method.
2. Pictures that use less memory between the effects. The result is almost the same.
3. The frame generation quality `high`. It needs less memory than `medium` at 8K, but can be slower.
4. Frame generation before VSR. This can be slower, because VSR then also processes the generated frames.
5. Methods 3 and 4 together.

The tool shows a warning for methods 3, 4 and 5.
Each test keeps 400 MB of GPU memory free. If no method fits, the tool tries the last one again without this reserve.
If that fits, the tool converts the video and shows a warning, because the conversion can fail. If it does not fit, the tool gives an error.

## Limits

- H.264 output cannot be HDR, and AV1 output is always 4:2:0.
- SVT-AV1 needs much system memory. In a test on a computer with 32 GB, it could not encode 15360x8640.
- The tool does not change HDR video to SDR.
- The tool does not find interlaced video that has no interlaced mark. It does not restore the 24 fps of films in 60i video.
- NVENC writes AV1 files without a level limit. A player that needs the level can refuse them.

## Install a downloaded wheel

Each [release](https://github.com/v1-p0/vsr-converter/releases) has a wheel. To install a wheel that you downloaded, add the package index of NVIDIA:

```sh
uv tool install --index https://pypi.nvidia.com ./vsr_converter-0.1.0-py3-none-any.whl
```

## Check a downloaded file

`SHA256SUMS` in each release has the checksums. To check that the workflow of this repository made a file, use the
[GitHub CLI](https://cli.github.com).

```sh
gh attestation verify vsr_converter-VERSION-py3-none-any.whl --repo v1-p0/vsr-converter
```
