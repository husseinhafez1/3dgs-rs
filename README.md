# 3dgs-rs

A real-time 3D Gaussian splatting renderer written in Rust with [wgpu](https://wgpu.rs/).

Tested with ~1 million splats rendered in real time:

| Scene | Splats | Source |
|---|---|---|
| **"SHPO1" ("My cat – Shpo!")** by [geor](https://superspl.at/user/geor) | 546k | [SuperSplat](https://superspl.at/scene/32dd9d7e) · CC BY 4.0 |
| **"Back to the future cafe"** by [alatienda](https://superspl.at/user/alatienda) | 997k | [SuperSplat](https://superspl.at/scene/b49c8638) · CC BY 4.0 |

![SHPO1](images/scene.png)

![Back to the future cafe](images/scene1.png)

![south_building](images/south_building.png)

Tested on an NVIDIA GeForce RTX 2070 Max-Q, 8 GB VRAM on Fedora Linux 44 using the Vulkan API (wgpu)

## Requirements

- `make`
- [Rust](https://rustup.rs/) (stable) with Cargo
- A GPU with a Vulkan (Linux/Windows), Metal (macOS), or DX12 driver

## Usage

```bash
make                          # run the release build (default)
make run SCENE=path/to.ply    # run a specific scene
make run-debug SCENE=...      # run the debug build
make build                    # build the release binary
make install                  # install `wsplat` to ~/.cargo/bin
make help                     # list all targets
```

`SCENE` is passed to the renderer as its first argument. When omitted, it
falls back to `wsplat/src/scene.ply`. Set `LOG=debug` (or `LOG=info`) to
change the log level.

## Creating a scene from COLMAP

`colmap_to_ply.py` trains 3D Gaussian splats from a COLMAP dataset (sparse
reconstruction + images) using gsplat, then exports a scene PLY:

```bash
.venv/bin/python colmap_to_ply.py path/to/colmap_scene scene.ply
make run SCENE=scene.ply
```

Training requires a CUDA GPU and a CUDA build of PyTorch, plus
`gsplat`, `pycolmap`, `numpy`, `Pillow`, and `scikit-learn` or `scipy`
(used to estimate initial splat sizes from nearest COLMAP points). The first
gsplat run JIT-compiles its CUDA kernels, which can take a few minutes; if
your default GCC is newer than `nvcc` supports, point `CC`/`CXX` at a
supported compiler (for example `CC=gcc-15 CXX=g++-15`).

Useful options: `--steps 15000` (default), `--downscale 4` (default; use
`--downscale 8` for much faster training on large images), `--sh-degree 3`
(default), `--init-opacity`, `--init-scale`, `--max-scale-percentile`, and
`--ssim-lambda`. Run `colmap_to_ply.py --help` for all options. Training uses
the COLMAP world coordinates and writes a standard 3DGS PLY directly usable
by `wsplat`.