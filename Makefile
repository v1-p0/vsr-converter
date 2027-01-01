# ABOUTME: Shortcuts to run the checks and tests locally. Pipelines do not use this file.
# ABOUTME: "make test" needs an NVIDIA GPU. "make test-cpu" runs the tests that do not need one.
.DEFAULT_GOAL := help

.PHONY: help all install lint fmt-fix typecheck test test-cpu scan nix-check package package-test

help: ## Show the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_ -]+:.*## / {printf "  %-22s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

all: install lint typecheck test scan ## Run install, lint, typecheck, test and scan

install: ## Install the locked dependencies
	uv sync --locked

lint: ## Check the code and its format
	uv run ruff check
	uv run ruff format --check

fmt-fix: ## Correct the code and its format
	uv run ruff check --fix
	uv run ruff format

typecheck: ## Check the types
	uv run pyright

test: ## Run all the tests (needs an NVIDIA GPU)
	uv run pytest

test-cpu: ## Run the tests that need no GPU
	uv run pytest -m "not gpu"

# Scans the files, not the history, so it also works before the first commit.
scan: ## Scan the files for secrets (needs betterleaks)
	betterleaks auto --redact src tests docs scripts packaging flake.nix README.md CHANGELOG.md CONTRIBUTING.md SECURITY.md pyproject.toml

nix-check: ## Build the Nix package and run its command (needs nix)
	nix --extra-experimental-features 'nix-command flakes' build --no-link --print-build-logs .#checks.x86_64-linux.commands

package: ## Build the release files in dist/ (needs buildah)
	scripts/package.sh

package-test: ## Install the release files and build the image (needs bats, buildah and podman)
	bats tests/packaging
