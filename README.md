# 3dgs-rs

A minimal 3D Gaussian Splatting renderer written in Rust.

It uses [wgpu](https://github.com/gfx-rs/wgpu) for rendering and [rust-gpu](https://github.com/Rust-GPU/rust-gpu) for writing the GPU shaders in Rust.

The current renderer handles around **200k Gaussian splats** in real time.

![Result](images/tomatoes.png)
![porcupine](images/porupine.png)

## Build

```bash
cargo run --release
````

## Controls

* `WASD` — move the camera
* Mouse movement — rotate the camera
* Mouse wheel — zoom
* `Esc` — toggle cursor lock

## Next

The current implementation sorts translucent splats back-to-front on the CPU.

The next step is to move sorting to the GPU using **compute shaders**, avoiding CPU-side sorting and reducing per-frame CPU/GPU synchronization.
