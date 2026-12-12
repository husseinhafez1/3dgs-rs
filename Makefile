# 3dgs-rs
#
# Requirements: make, a Rust toolchain (stable, via rustup), and a GPU
# with a working Vulkan/Metal/DX12 driver.
#
# SCENE is passed to the renderer as its first argument. When empty, the
# renderer falls back to wsplat/src/scene.ply.

CARGO   ?= cargo
MANIFEST := wsplat/Cargo.toml
# App progress at info level; keep dependency noise and calloop's known
# Wayland chatter out of the console.
LOG     ?= warn,wsplat=info,calloop=error
SCENE   ?=

ifeq ($(strip $(SCENE)),)
SCENE_ARG :=
else
SCENE_ARG := "$(SCENE)"
endif

.DEFAULT_GOAL := run

.PHONY: all run run-debug build build-debug check test fmt clippy install clean help

all: run

## Run the release build (default target)
run:
	RUST_LOG=$(LOG) $(CARGO) run --release --manifest-path $(MANIFEST) -- $(SCENE_ARG)

## Run the debug build
run-debug:
	RUST_LOG=$(LOG) $(CARGO) run --manifest-path $(MANIFEST) -- $(SCENE_ARG)

## Build the release binary
build:
	$(CARGO) build --release --manifest-path $(MANIFEST)

## Build the debug binary
build-debug:
	$(CARGO) build --manifest-path $(MANIFEST)

## Type-check without producing a binary
check:
	$(CARGO) check --manifest-path $(MANIFEST)

## Run the test suite
test:
	$(CARGO) test --manifest-path $(MANIFEST)

## Format the code
fmt:
	$(CARGO) fmt --manifest-path $(MANIFEST)

## Run clippy lints
clippy:
	$(CARGO) clippy --manifest-path $(MANIFEST) --all-targets

## Install the release binary to ~/.cargo/bin
install:
	$(CARGO) install --path wsplat

## Remove build artifacts
clean:
	$(CARGO) clean --manifest-path $(MANIFEST)

## Show this help
help:
	@echo "3dgs-rs"
	@echo ""
	@echo "Usage:"
	@echo "  make                          run release build (default)"
	@echo "  make run SCENE=path/to.ply    run release build with a scene"
	@echo "  make run-debug SCENE=...      run debug build"
	@echo "  make build | build-debug      build only"
	@echo "  make check | test | fmt       development helpers"
	@echo "  make clippy                   run lints"
	@echo "  make install                  install binary to ~/.cargo/bin"
	@echo "  make clean                    remove build artifacts"
	@echo ""
	@echo "Requires: make, Rust (stable, via rustup), Vulkan/Metal/DX12 GPU driver."
