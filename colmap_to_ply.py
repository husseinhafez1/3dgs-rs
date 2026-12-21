#!/usr/bin/env python3
"""Train 3D Gaussian splats from a COLMAP dataset and export a scene PLY.

Uses gsplat's rasterizer and densification strategy to optimize Gaussians
initialized from the COLMAP sparse points, then writes a standard 3DGS PLY.

Usage:
    python colmap_to_ply.py <colmap_input> [output.ply] [--steps 15000]
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def find_colmap_paths(colmap_input: Path) -> tuple[Path, Path]:
    """Resolve a COLMAP dataset root/sparse dir/file to (model_dir, images_dir)."""
    colmap_input = colmap_input.expanduser().resolve()

    if colmap_input.is_file():
        model_dir = colmap_input.parent
    elif colmap_input.is_dir():
        sparse_dir = colmap_input / "sparse"
        candidate_model_dirs = [
            sparse_dir / "0",
            sparse_dir,
            colmap_input,
        ]
        if sparse_dir.is_dir():
            candidate_model_dirs.extend(
                sorted(p for p in sparse_dir.iterdir() if p.is_dir())
            )

        model_dir = None
        for directory in candidate_model_dirs:
            if any(
                (directory / name).is_file()
                for name in ("cameras.bin", "cameras.txt")
            ) and any(
                (directory / name).is_file()
                for name in ("images.bin", "images.txt")
            ):
                model_dir = directory
                break
        if model_dir is None:
            raise FileNotFoundError(
                f"Could not find a COLMAP sparse model (cameras/images) under: {colmap_input}"
            )
    else:
        raise FileNotFoundError(f"COLMAP input not found: {colmap_input}")

    image_dir_candidates = [
        model_dir.parent / "images",
        model_dir.parent.parent / "images",
        colmap_input / "images" if colmap_input.is_dir() else model_dir / "images",
        model_dir / "images",
    ]
    # Also check the dataset root if colmap_input is a file or sparse directory.
    if colmap_input.is_dir():
        image_dir_candidates.insert(0, colmap_input / "images")
    else:
        for ancestor in colmap_input.parents:
            image_dir_candidates.append(ancestor / "images")

    images_dir = None
    seen: set[Path] = set()
    for candidate in image_dir_candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_dir():
            images_dir = candidate
            break

    if images_dir is None:
        tried = "\n  ".join(str(p) for p in seen)
        raise FileNotFoundError(
            "Could not find the COLMAP images directory. Looked in:\n  " + tried
        )

    return model_dir, images_dir


def _camera_model_name(camera) -> str:
    model_name = getattr(camera, "model_name", "")
    if model_name:
        return str(model_name).replace("CameraModelId.", "")
    model = getattr(camera, "model", "")
    return getattr(model, "name", str(model)).replace("CameraModelId.", "")


def load_colmap_data(
    model_dir: Path,
    images_dir: Path,
    downscale: int,
):
    """Load cameras, poses, undistorted/downscaled images, and sparse points."""
    import copy

    import pycolmap
    from PIL import Image

    reconstruction = pycolmap.Reconstruction(str(model_dir))

    cameras = {int(k): v for k, v in reconstruction.cameras.items()}
    images = {int(k): v for k, v in reconstruction.images.items()}
    image_ids = [int(i) for i in reconstruction.reg_image_ids()]
    if not image_ids:
        raise ValueError("COLMAP reconstruction contains no registered images.")

    # Downscale cameras once; pycolmap also undistorts images/distorted models.
    scaled_cameras: dict[int, object] = {}
    camera_models: dict[int, str] = {}
    for camera_id, camera in cameras.items():
        model_name = _camera_model_name(camera)
        camera_models[camera_id] = model_name
        scaled = copy.deepcopy(camera)
        if downscale > 1:
            scaled.rescale(1.0 / downscale)
        scaled_cameras[camera_id] = scaled

    undistort_options = pycolmap.UndistortCameraOptions()

    dataset_images = []
    poses = []
    intrinsics = []
    names = []
    widths = []
    heights = []

    for image_id in image_ids:
        image = images[image_id]
        camera_id = int(image.camera_id)
        model_name = camera_models[camera_id]
        camera = scaled_cameras[camera_id]

        image_path = images_dir / image.name
        if not image_path.is_file():
            raise FileNotFoundError(f"COLMAP image not found: {image_path}")

        with Image.open(image_path) as pil_img:
            pil_img = pil_img.convert("RGB")
            pil_img = pil_img.resize(
                (int(camera.width), int(camera.height)), Image.LANCZOS
            )
            img_np = np.asarray(pil_img, dtype=np.uint8).copy()

        if model_name in {"SIMPLE_PINHOLE", "PINHOLE"}:
            undistorted_camera = camera
            undistorted_np = img_np
        else:
            bitmap = pycolmap.Bitmap.from_array(np.ascontiguousarray(img_np))
            undistorted_bitmap, undistorted_camera = pycolmap.undistort_image(
                undistort_options, bitmap, camera
            )
            undistorted_np = np.array(
                undistorted_bitmap.to_array(), dtype=np.uint8, copy=True
            )
        img_np = undistorted_np

        K = np.asarray(
            undistorted_camera.calibration_matrix(), dtype=np.float32
        )
        out_w = int(undistorted_camera.width)
        out_h = int(undistorted_camera.height)

        cam_from_world = image.cam_from_world
        if callable(cam_from_world):
            cam_from_world = cam_from_world()
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :4] = np.asarray(cam_from_world.matrix(), dtype=np.float64)
        camtoworld = np.linalg.inv(w2c).astype(np.float32)

        dataset_images.append(np.ascontiguousarray(img_np))
        poses.append(camtoworld)
        intrinsics.append(K)
        names.append(image.name)
        widths.append(out_w)
        heights.append(out_h)

    points3d = {int(k): v for k, v in reconstruction.points3D.items()}
    if not points3d:
        raise ValueError("COLMAP reconstruction contains no 3D points.")
    point_ids = sorted(points3d)
    points = np.array([points3d[i].xyz for i in point_ids], dtype=np.float32)
    colors = np.array(
        [points3d[i].color for i in point_ids], dtype=np.uint8
    ).reshape(-1, 3)

    poses_np = np.stack(poses, axis=0)
    Ks_np = np.stack(intrinsics, axis=0)

    cam_centers = poses_np[:, :3, 3]
    scene_center = cam_centers.mean(axis=0)
    scene_scale = float(
        np.linalg.norm(cam_centers - scene_center, axis=1).max()
    )
    if not np.isfinite(scene_scale) or scene_scale <= 0.0:
        scene_scale = 1.0

    return {
        "images": dataset_images,
        "poses": poses_np,
        "Ks": Ks_np,
        "names": names,
        "widths": widths,
        "heights": heights,
        "points": points,
        "colors": colors,
        "scene_scale": scene_scale,
    }


def _nearest_neighbor_distances(points: np.ndarray, k: int = 4) -> np.ndarray:
    """Return distances to the k-1 nearest neighbors of each point."""
    n = len(points)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)
    k = min(k, n)
    try:
        from sklearn.neighbors import NearestNeighbors

        nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(points)
        distances, _ = nn.kneighbors(points)
        return distances[:, 1:]
    except ImportError:
        pass
    try:
        from scipy.spatial import cKDTree

        distances, _ = cKDTree(points).query(points, k=k)
        if distances.ndim == 1:
            distances = distances[:, None]
        return distances[:, 1:]
    except ImportError:
        pass
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    fallback = extent / max(n ** (1.0 / 3.0), 1.0) * 0.25
    return np.full((n, k - 1), fallback, dtype=np.float64)


def rgb_to_sh(rgb):
    return (rgb - 0.5) / SH_C0


def create_splats(
    points: np.ndarray,
    colors: np.ndarray,
    scene_scale: float,
    sh_degree: int,
    init_opacity: float,
    init_scale: float,
    max_scale_percentile: float,
    device: str,
):
    """Initialize gsplat parameters and optimizers from COLMAP points."""
    import torch

    points_t = torch.from_numpy(points.astype(np.float32))
    rgbs = torch.from_numpy(colors.astype(np.float32) / 255.0)

    neighbor_dists = _nearest_neighbor_distances(points, k=4)
    dist_avg = np.sqrt(np.mean(neighbor_dists.astype(np.float64) ** 2, axis=1))
    dist_avg = np.maximum(dist_avg, 1e-8)
    if max_scale_percentile < 100.0:
        dist_avg = np.minimum(
            dist_avg, np.percentile(dist_avg, max_scale_percentile)
        )

    dist_avg = np.clip(dist_avg, 1e-4 * scene_scale, None)
    scales = np.log(dist_avg * init_scale).astype(np.float32)
    scales_t = torch.from_numpy(scales).unsqueeze(-1).repeat(1, 3)

    num_points = points_t.shape[0]
    quats_t = torch.rand((num_points, 4), dtype=torch.float32)
    opacities_t = torch.logit(torch.full((num_points,), float(init_opacity)))

    colors_sh = torch.zeros(
        (num_points, (sh_degree + 1) ** 2, 3), dtype=torch.float32
    )
    colors_sh[:, 0, :] = rgb_to_sh(rgbs)

    params = [
        ("means", points_t, 1.6e-4 * scene_scale),
        ("scales", scales_t, 5e-3),
        ("quats", quats_t, 1e-3),
        ("opacities", opacities_t, 5e-2),
        ("sh0", colors_sh[:, :1, :].clone(), 2.5e-3),
        ("shN", colors_sh[:, 1:, :].clone(), 2.5e-3 / 20.0),
    ]

    splats = torch.nn.ParameterDict(
        {name: torch.nn.Parameter(value) for name, value, _ in params}
    ).to(device)

    optimizers = {}
    for name, _, lr in params:
        optimizers[name] = torch.optim.Adam(
            [{"params": splats[name], "lr": lr, "name": name}],
            eps=1e-15,
            betas=(0.9, 0.999),
        )
    return splats, optimizers


def _ssim(img1, img2):
    """Simple Gaussian-window SSIM for [B, C, H, W] tensors in [0, 1]."""
    import torch
    import torch.nn.functional as F

    channels = img1.shape[1]
    window_size = 11
    sigma = 1.5
    coords = torch.arange(window_size, device=img1.device, dtype=img1.dtype)
    coords = coords - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :]).reshape(1, 1, window_size, window_size)
    window = window.repeat(channels, 1, 1, 1)

    pad = window_size // 2

    def filter(x):
        return F.conv2d(x, window, padding=pad, groups=channels)

    mu1 = filter(img1)
    mu2 = filter(img2)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = filter(img1 * img1) - mu1_sq
    sigma2_sq = filter(img2 * img2) - mu2_sq
    sigma12 = filter(img1 * img2) - mu12

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean()


def _configure_gsplat_jit_environment():
    """Set deterministic JIT build flags and a compatible host compiler."""
    import torch

    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    def compiler_major(compiler: str) -> int | None:
        try:
            out = subprocess.check_output(
                [compiler, "-dumpfullversion", "-dumpversion"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return int(out.split(".")[0])
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    nvcc = shutil.which("nvcc")
    if nvcc is None and os.environ.get("CUDA_HOME"):
        nvcc = str(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc")
    if nvcc is None:
        return

    max_gcc = None
    try:
        header = (
            Path(nvcc).resolve().parent.parent
            / "include"
            / "crt"
            / "host_config.h"
        )
        match = re.search(r"#if __GNUC__ > (\d+)", header.read_text(errors="ignore"))
        if match:
            max_gcc = int(match.group(1))
    except OSError:
        pass
    if max_gcc is None:
        return

    for env_name, base, prefix in (("CC", "gcc", "gcc"), ("CXX", "g++", "g++")):
        if env_name in os.environ:
            continue
        compiler = shutil.which(base)
        major = compiler_major(compiler) if compiler else None
        if major is not None and major > max_gcc:
            for version in range(max_gcc, 8, -1):
                candidate = shutil.which(f"{prefix}-{version}")
                if candidate:
                    os.environ[env_name] = candidate
                    break


def train_splats(
    data,
    output_path: Path,
    steps: int,
    sh_degree: int,
    sh_degree_interval: int,
    init_opacity: float,
    init_scale: float,
    max_scale_percentile: float,
    ssim_lambda: float,
    seed: int,
    print_every: int,
    device: str,
):
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError(
            "gsplat training requires a CUDA-enabled PyTorch build. "
            "Install CUDA PyTorch in the venv and make sure a GPU is available."
        )
    _configure_gsplat_jit_environment()
    from gsplat import DefaultStrategy, export_splats, rasterization

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    scene_scale = data["scene_scale"] * 1.1
    splats, optimizers = create_splats(
        data["points"],
        data["colors"],
        scene_scale=scene_scale,
        sh_degree=sh_degree,
        init_opacity=init_opacity,
        init_scale=init_scale,
        max_scale_percentile=max_scale_percentile,
        device=device,
    )

    strategy = DefaultStrategy(verbose=False)
    strategy.refine_start_iter = min(500, max(1, steps // 10))
    strategy.refine_stop_iter = min(15000, max(strategy.refine_start_iter + 1, int(steps * 0.75)))
    strategy.reset_every = min(3000, max(1, steps // 4))
    strategy.refine_every = max(1, min(100, strategy.reset_every // 2))
    strategy.check_sanity(splats, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    means_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / max(steps, 1))
    )

    poses = torch.from_numpy(data["poses"]).to(device)
    Ks = torch.from_numpy(data["Ks"]).to(device)
    images = data["images"]
    widths = data["widths"]
    heights = data["heights"]
    num_images = len(images)
    print(
        f"Training {len(splats['means']):,} initial Gaussians on {num_images} images "
        f"({widths[0]}x{heights[0]}) for {steps} steps on {device}..."
    )

    # Build per-step sampled image on demand; keep images as uint8 numpy arrays.
    global_tic = time.time()
    last_loss = float("nan")
    current_step = 0

    def export():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            quats = splats["quats"]
            quats = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            export_splats(
                means=splats["means"],
                scales=splats["scales"],
                quats=quats,
                opacities=splats["opacities"],
                sh0=splats["sh0"],
                shN=splats["shN"],
                format="ply",
                save_to=str(output_path),
            )

    try:
        for step in range(steps):
            current_step = step
            idx = random.randrange(num_images)
            width, height = widths[idx], heights[idx]
            pixels = (
                torch.from_numpy(images[idx])
                .to(device=device, dtype=torch.float32)
                .div_(255.0)
                .unsqueeze(0)
            )
            camtoworlds = poses[idx].unsqueeze(0)
            viewmats = torch.linalg.inv(camtoworlds)
            K = Ks[idx].unsqueeze(0)

            sh_degree_to_use = min(step // sh_degree_interval, sh_degree)
            colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
            render_colors, render_alphas, info = rasterization(
                means=splats["means"],
                quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=colors,
                viewmats=viewmats,
                Ks=K,
                width=width,
                height=height,
                packed=False,
                absgrad=False,
                rasterize_mode="classic",
                sh_degree=sh_degree_to_use,
                eps2d=0.3,
                near_plane=0.01,
            )

            strategy.step_pre_backward(
                params=splats,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
            )
            l1loss = F.l1_loss(render_colors, pixels)
            ssimloss = 1.0 - _ssim(
                render_colors.permute(0, 3, 1, 2),
                pixels.permute(0, 3, 1, 2),
            )
            loss = l1loss * (1.0 - ssim_lambda) + ssimloss * ssim_lambda
            loss.backward()
            last_loss = float(loss.item())

            for optimizer in optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            means_scheduler.step()

            strategy.step_post_backward(
                params=splats,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
                packed=False,
            )

            if step % print_every == 0 or step == steps - 1:
                elapsed = time.time() - global_tic
                rate = (step + 1) / max(elapsed, 1e-6)
                print(
                    f"step {step + 1}/{steps} | loss={last_loss:.4f} | "
                    f"gaussians={len(splats['means']):,} | "
                    f"{rate:.2f} it/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\nTraining interrupted; exporting current splats...")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA OOM: increase --downscale or reduce points") from exc
        raise

    export()
    print(
        f"Wrote {len(splats['means']):,} trained splats to {output_path} "
        f"(last loss={last_loss:.4f})"
    )


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the gsplat training options shared by the CLI entry points."""
    parser.add_argument("--steps", type=int, default=15000, help="Training steps (default: 15000).")
    parser.add_argument(
        "--downscale",
        type=int,
        default=4,
        help="Downscale images and intrinsics by this integer factor (default: 4).",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=3,
        choices=(0, 1, 2, 3),
        help="Maximum spherical harmonics degree (default: 3).",
    )
    parser.add_argument(
        "--sh-degree-interval",
        type=int,
        default=1000,
        help="Increase SH degree every N steps (default: 1000).",
    )
    parser.add_argument(
        "--init-opacity",
        type=float,
        default=0.1,
        help="Initial opacity in (0, 1) (default: 0.1).",
    )
    parser.add_argument(
        "--init-scale",
        type=float,
        default=1.0,
        help="Multiplier on neighbor-distance initial scales (default: 1.0).",
    )
    parser.add_argument(
        "--max-scale-percentile",
        type=float,
        default=99.0,
        help=(
            "Clamp initial neighbor-distance scales to this percentile; "
            "100 disables clamping (default: 99)."
        ),
    )
    parser.add_argument(
        "--ssim-lambda",
        type=float,
        default=0.2,
        help="Weight of SSIM loss vs L1 loss (default: 0.2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--print-every",
        type=int,
        default=100,
        help="Print progress every N steps (default: 100).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device (default: cuda).",
    )


def validate_training_arguments(args: argparse.Namespace) -> str | None:
    """Return an error message for invalid training options, or None."""
    if args.steps <= 0:
        return "--steps must be positive"
    if args.downscale <= 0:
        return "--downscale must be positive"
    if not 0.0 < args.init_opacity < 1.0:
        return "--init-opacity must be strictly between 0 and 1"
    if args.init_scale <= 0.0:
        return "--init-scale must be positive"
    if not 0.0 < args.max_scale_percentile <= 100.0:
        return "--max-scale-percentile must be in (0, 100]"
    if not 0.0 <= args.ssim_lambda <= 1.0:
        return "--ssim-lambda must be in [0, 1]"
    if args.sh_degree_interval <= 0:
        return "--sh-degree-interval must be positive"
    return None


def run_training(colmap_input: Path, output: Path, args: argparse.Namespace) -> None:
    """Load a COLMAP dataset and train/export a gsplat PLY."""
    model_dir, images_dir = find_colmap_paths(colmap_input)
    print(f"COLMAP model: {model_dir}")
    print(f"Images:       {images_dir}")
    data = load_colmap_data(model_dir, images_dir, args.downscale)
    print(
        f"Loaded {len(data['images'])} images, {len(data['points']):,} points, "
        f"scene scale={data['scene_scale']:.3f}"
    )
    train_splats(
        data,
        output_path=output.expanduser().resolve(),
        steps=args.steps,
        sh_degree=args.sh_degree,
        sh_degree_interval=args.sh_degree_interval,
        init_opacity=args.init_opacity,
        init_scale=args.init_scale,
        max_scale_percentile=args.max_scale_percentile,
        ssim_lambda=args.ssim_lambda,
        seed=args.seed,
        print_every=args.print_every,
        device=args.device,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train 3D Gaussian splats from a COLMAP dataset with gsplat and "
            "export a scene PLY."
        )
    )
    parser.add_argument(
        "colmap_input",
        type=Path,
        help=(
            "COLMAP dataset directory (containing sparse/ and images/), "
            "sparse model directory, or a COLMAP file inside it."
        ),
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("scene.ply"),
        help="Output PLY path (default: scene.ply).",
    )
    add_training_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    error = validate_training_arguments(args)
    if error is not None:
        print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        run_training(args.colmap_input, args.output, args)
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
