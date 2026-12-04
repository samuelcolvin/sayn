.DEFAULT_GOAL := all

.PHONY: install-dev  ## Install the prek git hooks (rustfmt + clippy on commit)
install-dev:
	uvx prek install --install-hooks

.PHONY: format  ## Auto-format rust source files
format:
	cargo fmt

.PHONY: lint-rs  ## Run clippy, warnings as errors
lint-rs:
	cargo clippy --all-targets -- -D warnings

.PHONY: lint  ## Format, then lint rust source files
lint: format lint-rs

.PHONY: test  ## Run unit tests
test:
	cargo test

.PHONY: install  ## Build and install the sayn CLI to ~/.cargo/bin
install:
	cargo install --path . --locked

.PHONY: all  ## Format, lint and test
all: format lint test
