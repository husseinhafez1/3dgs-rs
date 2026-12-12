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

## Run

```bash
cd wsplat
cargo run --release
```