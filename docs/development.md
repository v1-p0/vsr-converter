# Development

## Tests and packages

```sh
make install    # the locked dependencies
make lint       # ruff
make typecheck  # pyright
make test       # all tests, needs an NVIDIA GPU
make test-cpu   # only the tests that need no GPU

make package       # build the release files in dist/, needs buildah
make package-test  # install the release files in containers and build the image, needs bats, buildah and podman
make nix-check     # build the Nix package and run its command, needs nix
```

The tests also need the `ffmpeg` command with libx264 and libx265.
`make` shows all the targets. CI has no GPU, so it runs only the tests of `make test-cpu`. Run `make test` before you merge a change.

## Release

1. Change `version` in `pyproject.toml` and run `uv lock`.
2. Change `pkgver` in `packaging/aur/vsr-converter-bin/PKGBUILD`. In that folder, run `makepkg --printsrcinfo > .SRCINFO`.
3. In `CHANGELOG.md`, change the title `Unreleased` to the version. The release fails without this section.
4. Merge the change.
5. Push a tag with the same version, for example `v0.1.0`.

The `Release` workflow builds and tests the files. Then it makes a GitHub Release with `SHA256SUMS`, an SBOM and a build attestation.
The text of the release is the section of the version in `CHANGELOG.md`.

## Reference pages

[`docs/reference/`](reference/README.md) has reference pages for the Python package and a list of the files.
GitHub Actions generates them from the sources. Do not edit them.
