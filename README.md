# 3dgs-rs

A real-time 3D Gaussian splatting renderer written in Rust with [wgpu](https://wgpu.rs/).

Tested with ~1 million splats rendered in real time:

| Scene | Splats | Source |
|---|---|---|
| **"SHPO1" ("My cat – Shpo!")** by [geor](https://superspl.at/user/geor) | 546k | [SuperSplat](https://superspl.at/scene/32dd9d7e) · CC BY 4.0 |
| **"Back to the future cafe"** by [alatienda](https://superspl.at/user/alatienda) | 997k | [SuperSplat](https://superspl.at/scene/b49c8638) · CC BY 4.0 |

![SHPO1](images/scene.png)

![Back to the future cafe](images/scene1.png)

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