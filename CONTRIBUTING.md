# Contribute

## Report a bug

Use the form for bug reports. Remove private file names and paths from the output first.

## Send a change

1. For a large change, open an issue first.
2. Write a test that fails without your change. [Development](docs/development.md) tells you how to run the tests.
3. Run `make lint typecheck test-cpu`. If you have an NVIDIA GPU, run `make test` too, because CI has none.
4. Open the pull request. Tell us which GPU you used.

The maintainers work in a different repository and copy it to this one. They do not merge your pull request with the button.
They copy your change, name you in the commit message, and then close the pull request.

Your change gets the MIT license.
