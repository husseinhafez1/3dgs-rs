# 3dgs-rs

Real-time 3D Gaussian splatting renderer in Rust with [wgpu](https://wgpu.rs/).

![SHPO1](images/scene.png)

![Back to the future cafe](images/scene1.png)

## Training results

Trained from COLMAP (south building):

![South building trained from COLMAP](images/south_building.png)

Trained from video ([source](https://www.pexels.com/video/drone-orbit-over-a-old-tower-19395349/)):

![Drone orbit over an old tower trained from video](images/drone.png)

Tested on an NVIDIA GeForce RTX 2070 Max-Q (8 GB VRAM), Fedora Linux 44, Vulkan.

## Requirements

- `make`, Rust (stable), and a Vulkan/Metal/DX12 GPU driver
- Scene creation: CUDA PyTorch with `gsplat`, `pycolmap`, `numpy`, `Pillow`,
  `scikit-learn` or `scipy`, plus `opencv-python-headless` for video

```bash
# Install CUDA-enabled PyTorch first, then:
uv pip install --python .venv/bin/python -r requirements.txt
```

## Usage

```bash
make                          # run release build
make run SCENE=path/to.ply    # run a scene
make build                    # build release binary
make install                  # install wsplat to ~/.cargo/bin
make help                     # list targets
```

`SCENE` defaults to `wsplat/src/scene.ply`; `LOG=debug` enables debug logs.

## Creating scenes

```bash
make scene-video VIDEO=path/to/video.mp4 OUT=scene.ply
make scene-colmap COLMAP=path/to/colmap_scene OUT=scene.ply
make scene INPUT=path/to/video_or_colmap OUT=scene.ply
```

`make_scene.py` samples sharp frames from video with OpenCV, runs pycolmap
feature extraction, sequential matching, incremental mapping, and undistortion,
then trains with gsplat and exports a `wsplat`-compatible 3DGS PLY. COLMAP
inputs skip reconstruction. `colmap_to_ply.py <colmap_input> [output.ply]`
also works directly.

Useful Make options: `FPS=2`, `SHARPNESS=80`, `MAX_FRAME_SIZE=1920`,
`COLMAP_THREADS=4`, `OVERLAP=10`, `CAMERA_MODEL=SIMPLE_RADIAL`,
`WORKSPACE=dir`, `STEPS=15000`, `DOWNSCALE=4`, `SH_DEGREE=3`,
`EXTRA_ARGS=...`. Lower `COLMAP_THREADS`/`MAX_FRAME_SIZE` if COLMAP runs out of
RAM. Video workspaces default to `<video_stem>_colmap/`.

The first gsplat run JIT-compiles CUDA kernels; point `CC`/`CXX` at a compiler
supported by `nvcc` if needed. Run `--help` on `make_scene.py` or
`colmap_to_ply.py` for all options.
