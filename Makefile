.DEFAULT_GOAL := all

.PHONY: format  ## Auto-format rust source files
format:
	cargo fmt

.PHONY: lint  ## Lint rust source files
lint:
	cargo fmt
	cargo clippy --all-targets -- -D warnings

.PHONY: test  ## Run unit tests
test:
	cargo test

.PHONY: all  ## Format, lint and test
all: format lint test
