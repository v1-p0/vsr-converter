# Security

## Report a problem

Do not open a public issue for a security problem. On GitHub, open the tab "Security" of this repository and click
"Report a vulnerability". Only the maintainers can read that report.

Tell us the version, the steps and the effect of the problem. If a video file causes it, tell us how to make such a file.

Only the newest release gets corrections.

## Video files from other people

The tool decodes video with the FFmpeg libraries in PyAV and with the NVIDIA driver. It has no sandbox.
An error in these programs can be a security problem when you open a prepared file.
Install the newest driver and the newest release, and be careful with files from people that you do not know.
