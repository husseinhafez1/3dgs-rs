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

# Python scene-building pipeline defaults.
PYTHON      ?= .venv/bin/python
COLMAP      ?=
VIDEO       ?=
INPUT       ?=
OUT         ?= scene.ply
WORKSPACE   ?=
FPS         ?= 2
SHARPNESS   ?= 80
MAX_FRAME_SIZE ?= 1920
COLMAP_THREADS ?= 4
OVERLAP     ?= 10
CAMERA_MODEL ?= SIMPLE_RADIAL
VOCAB_TREE  ?=
STEPS       ?= 15000
DOWNSCALE   ?= 4
SH_DEGREE   ?= 3
EXTRA_ARGS  ?=

ifeq ($(strip $(SCENE)),)
SCENE_ARG :=
else
SCENE_ARG := "$(SCENE)"
endif

VIDEO_WORKSPACE_ARG := $(if $(strip $(WORKSPACE)),--workspace "$(WORKSPACE)",)
VOCAB_TREE_ARG := $(if $(strip $(VOCAB_TREE)),--vocab-tree "$(VOCAB_TREE)",)

.DEFAULT_GOAL := run

.PHONY: all run run-debug build build-debug check test fmt clippy install clean help \
        scene scene-video scene-colmap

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

## Build a scene PLY from a video (sharp frame sampling + pycolmap + gsplat)
scene-video:
	@if [ -z "$(strip $(VIDEO))" ]; then \
		echo "error: set VIDEO=path/to/video.mp4" >&2; exit 2; \
	fi
	$(PYTHON) make_scene.py "$(VIDEO)" "$(OUT)" --mode video \
		--fps $(FPS) --min-sharpness $(SHARPNESS) --overlap $(OVERLAP) \
		--max-frame-size $(MAX_FRAME_SIZE) --colmap-threads $(COLMAP_THREADS) \
		--camera-model "$(CAMERA_MODEL)" \
		$(VIDEO_WORKSPACE_ARG) $(VOCAB_TREE_ARG) \
		--steps $(STEPS) --downscale $(DOWNSCALE) --sh-degree $(SH_DEGREE) \
		$(EXTRA_ARGS)

## Build a scene PLY from a COLMAP dataset (sparse model + images)
scene-colmap:
	@if [ -z "$(strip $(COLMAP))" ]; then \
		echo "error: set COLMAP=path/to/colmap_dataset" >&2; exit 2; \
	fi
	$(PYTHON) colmap_to_ply.py "$(COLMAP)" "$(OUT)" \
		--steps $(STEPS) --downscale $(DOWNSCALE) --sh-degree $(SH_DEGREE) \
		$(EXTRA_ARGS)

## Auto-detect INPUT as a video or COLMAP dataset and build a scene PLY
scene:
	@if [ -z "$(strip $(INPUT))" ]; then \
		echo "error: set INPUT=path/to/video_or_colmap_dataset" >&2; exit 2; \
	fi
	$(PYTHON) make_scene.py "$(INPUT)" "$(OUT)" \
		--fps $(FPS) --min-sharpness $(SHARPNESS) --overlap $(OVERLAP) \
		--max-frame-size $(MAX_FRAME_SIZE) --colmap-threads $(COLMAP_THREADS) \
		--camera-model "$(CAMERA_MODEL)" \
		$(VIDEO_WORKSPACE_ARG) $(VOCAB_TREE_ARG) \
		--steps $(STEPS) --downscale $(DOWNSCALE) --sh-degree $(SH_DEGREE) \
		$(EXTRA_ARGS)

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
	@echo "Scene pipelines:"
	@echo "  make scene-video VIDEO=clip.mp4 [OUT=scene.ply]"
	@echo "  make scene-colmap COLMAP=path/to/dataset [OUT=scene.ply]"
	@echo "  make scene INPUT=clip_or_dataset [OUT=scene.ply]"
	@echo "    Options: FPS=2 SHARPNESS=80 STEPS=15000 DOWNSCALE=4"
	@echo "             MAX_FRAME_SIZE=1920 COLMAP_THREADS=4"
	@echo "             WORKSPACE=dir CAMERA_MODEL=SIMPLE_RADIAL"
	@echo "             EXTRA_ARGS='--init-opacity 0.1 ...'"
	@echo ""
	@echo "Requires: make, Rust (stable, via rustup), Vulkan/Metal/DX12 GPU driver."
	@echo "Scene pipelines also require .venv Python with gsplat, pycolmap,"
	@echo "opencv-python(-headless), numpy, Pillow, and scikit-learn or scipy."
