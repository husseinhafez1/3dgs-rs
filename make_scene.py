#!/usr/bin/env python3
"""Build a trained 3DGS scene PLY from either a video or a COLMAP dataset.

For video input this script:
  1. samples sharp frames with OpenCV (variance of the Laplacian),
  2. runs pycolmap feature extraction, sequential matching, incremental
     mapping, and image undistortion,
  3. trains the gsplat model from the undistorted reconstruction and exports
     a standard 3DGS PLY.

For COLMAP input it goes straight to gsplat training via colmap_to_ply.py.

Usage:
    python make_scene.py <video-or-colmap-input> [output.ply] [options]
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

from colmap_to_ply import (
    add_training_arguments,
    run_training,
    validate_training_arguments,
)

VIDEO_EXTENSIONS = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
    ".wmv",
}
COLMAP_MODEL_FILES = {
    "cameras.bin",
    "cameras.txt",
    "images.bin",
    "images.txt",
    "points3D.bin",
    "points3D.txt",
}


def extract_frames(
    video_path: Path,
    image_dir: Path,
    target_fps: float = 2.0,
    min_sharpness: float = 80.0,
    max_frame_size: int = 1920,
) -> int:
    """Sample frames at target_fps, keep sharp ones, and cap their resolution."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Video input requires OpenCV. Install it with "
            "'uv pip install --python .venv/bin/python opencv-python-headless' "
            "or 'pip install opencv-python'."
        ) from exc

    if target_fps <= 0:
        raise ValueError("--fps must be positive")
    if min_sharpness < 0:
        raise ValueError("--min-sharpness must be non-negative")
    if max_frame_size < 0:
        raise ValueError("--max-frame-size must be non-negative")

    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if not native_fps or not math.isfinite(native_fps) or native_fps <= 0:
        native_fps = 30.0
    step = max(1, round(native_fps / target_fps))

    frame_idx = 0
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sharpness >= min_sharpness:
                    out_frame = frame
                    if max_frame_size > 0:
                        height, width = frame.shape[:2]
                        scale = max_frame_size / max(height, width)
                        if scale < 1.0:
                            new_size = (
                                max(1, round(width * scale)),
                                max(1, round(height * scale)),
                            )
                            out_frame = cv2.resize(
                                frame, new_size, interpolation=cv2.INTER_AREA
                            )
                    # Lexicographically ordered names keep the video sequence
                    # ordered for COLMAP's sequential matcher.
                    out_file = image_dir / f"frame_{saved:05d}.jpg"
                    if not cv2.imwrite(
                        str(out_file),
                        out_frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    ):
                        raise RuntimeError(f"Could not write frame: {out_file}")
                    saved += 1
            frame_idx += 1
    finally:
        cap.release()

    resize_note = (
        f" (longest side capped at {max_frame_size}px)"
        if max_frame_size > 0
        else " (original resolution)"
    )
    print(
        f"Read {frame_idx} video frames at {native_fps:.2f} fps "
        f"(every {step} frames) and kept {saved} with "
        f"Laplacian variance >= {min_sharpness:g}{resize_note}.",
        flush=True,
    )
    if saved < 2:
        raise RuntimeError(
            "Fewer than 2 sharp frames were extracted. Lower --min-sharpness, "
            "or check that the video decodes correctly."
        )
    return saved


def run_colmap_pipeline(
    workspace: Path,
    image_dir: Path,
    camera_model: str = "SIMPLE_RADIAL",
    camera_params: str = "",
    overlap: int = 10,
    vocab_tree: Path | None = None,
    num_threads: int = 4,
) -> Path:
    """Run pycolmap SfM on image_dir and return the undistorted dataset dir."""
    try:
        import pycolmap
    except ImportError as exc:
        raise ImportError(
            "COLMAP processing requires pycolmap. Install it with "
            "'uv pip install --python .venv/bin/python pycolmap'."
        ) from exc

    workspace.mkdir(parents=True, exist_ok=True)
    db_path = workspace / "database.db"
    sparse_dir = workspace / "sparse"
    undistorted_dir = workspace / "undistorted"

    # Always start COLMAP from a clean database/model/undistorted output so
    # stale frames or a previous partial reconstruction cannot leak in.
    for suffix in ("", "-shm", "-wal"):
        db_file = workspace / f"database.db{suffix}"
        if db_file.exists():
            db_file.unlink()
    for directory in (sparse_dir, undistorted_dir):
        if directory.exists():
            shutil.rmtree(directory)

    print(f"[1/4] Extracting COLMAP features from {image_dir}...", flush=True)
    reader_options = pycolmap.ImageReaderOptions()
    reader_options.camera_model = camera_model
    if camera_params:
        reader_options.camera_params = camera_params
    extraction_options = pycolmap.FeatureExtractionOptions()
    # Unbounded CPU thread counts let each SIFT worker hold a full-resolution
    # image and pyramid in memory, which can OOM-kill the whole process on
    # 4K video. Keep feature extraction bounded.
    extraction_options.num_threads = num_threads
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(image_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_options,
        extraction_options=extraction_options,
    )

    print("[2/4] Matching sequential video frames...", flush=True)
    pairing_options = pycolmap.SequentialPairingOptions()
    pairing_options.overlap = overlap
    pairing_options.quadratic_overlap = True
    pairing_options.num_threads = num_threads
    if vocab_tree is not None:
        vocab_tree = vocab_tree.expanduser().resolve()
        if not vocab_tree.is_file():
            raise FileNotFoundError(f"Vocabulary tree not found: {vocab_tree}")
        pairing_options.loop_detection = True
        pairing_options.vocab_tree_path = str(vocab_tree)
    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.num_threads = num_threads
    pycolmap.match_sequential(
        database_path=str(db_path),
        pairing_options=pairing_options,
        matching_options=matching_options,
    )

    print("[3/4] Running incremental COLMAP reconstruction...", flush=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.num_threads = num_threads
    mapper_options.mapper.num_threads = num_threads
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(image_dir),
        output_path=str(sparse_dir),
        options=mapper_options,
    )
    if not reconstructions:
        raise RuntimeError(
            "COLMAP failed to reconstruct any model. Try more frames "
            "(--fps), a lower --min-sharpness, or a different --camera-model."
        )

    best_idx = max(
        reconstructions,
        key=lambda idx: reconstructions[idx].num_reg_images(),
    )
    best_model = reconstructions[best_idx]
    model_path = sparse_dir / "best"
    model_path.mkdir(parents=True, exist_ok=True)
    best_model.write(str(model_path))
    print(
        f"Selected COLMAP model {best_idx}: "
        f"{best_model.num_reg_images()} registered images, "
        f"{best_model.num_points3D():,} points.",
        flush=True,
    )

    print("[4/4] Undistorting images and cameras...", flush=True)
    undistorted_dir.mkdir(parents=True, exist_ok=True)
    pycolmap.undistort_images(
        output_path=str(undistorted_dir),
        input_path=str(model_path),
        image_path=str(image_dir),
        num_threads=num_threads,
    )
    if not (undistorted_dir / "images").is_dir() or not (undistorted_dir / "sparse").is_dir():
        raise RuntimeError(
            f"pycolmap.undistort_images did not produce the expected layout in {undistorted_dir}"
        )
    return undistorted_dir


def resolve_mode(input_path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    if input_path.is_dir():
        return "colmap"
    if input_path.name in COLMAP_MODEL_FILES:
        return "colmap"
    if input_path.suffix.lower() in VIDEO_EXTENSIONS:
        return "video"
    # Treat unknown files as videos; OpenCV will report a clear error if the
    # file is not a decodable video.
    return "video"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a trained 3DGS scene PLY from a video or a COLMAP dataset. "
            "Video input is sampled to sharp frames, reconstructed with pycolmap, "
            "undistorted, and trained with gsplat."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help=(
            "Input video file, or a COLMAP dataset directory / sparse model "
            "directory / COLMAP model file."
        ),
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("scene.ply"),
        help="Output PLY path (default: scene.ply).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "video", "colmap"),
        default="auto",
        help="Input type (default: auto-detect from the path).",
    )

    video = parser.add_argument_group("video pipeline options")
    video.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Frame sampling rate for video input (default: 2.0).",
    )
    video.add_argument(
        "--min-sharpness",
        type=float,
        default=80.0,
        help=(
            "Minimum variance of the Laplacian for a sampled frame; lower for "
            "smooth indoor footage (default: 80.0)."
        ),
    )
    video.add_argument(
        "--max-frame-size",
        type=int,
        default=1920,
        help=(
            "Downscale saved video frames so their longest side is at most "
            "this many pixels; 0 keeps original resolution (default: 1920). "
            "Lower this or --colmap-threads if COLMAP runs out of RAM."
        ),
    )
    video.add_argument(
        "--colmap-threads",
        type=int,
        default=4,
        help=(
            "Maximum CPU threads for pycolmap feature extraction, matching, "
            "mapping, and undistortion (default: 4)."
        ),
    )
    video.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help=(
            "Directory for extracted frames, COLMAP database/sparse models, and "
            "undistorted images (default: <video_stem>_colmap next to the video)."
        ),
    )
    video.add_argument(
        "--camera-model",
        type=str,
        default="SIMPLE_RADIAL",
        help=(
            "COLMAP camera model for video frames (default: SIMPLE_RADIAL; "
            "use OPENCV_FISHEYE for fisheye footage)."
        ),
    )
    video.add_argument(
        "--camera-params",
        type=str,
        default="",
        help="Optional explicit COLMAP camera parameters.",
    )
    video.add_argument(
        "--overlap",
        type=int,
        default=10,
        help="Number of neighboring frames to match sequentially (default: 10).",
    )
    video.add_argument(
        "--vocab-tree",
        type=Path,
        default=None,
        help=(
            "Path to a COLMAP vocabulary tree. When set, enables sequential "
            "matching loop detection using that tree."
        ),
    )

    add_training_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    error = validate_training_arguments(args)
    if error is None:
        if args.fps <= 0:
            error = "--fps must be positive"
        elif args.min_sharpness < 0:
            error = "--min-sharpness must be non-negative"
        elif args.overlap < 1:
            error = "--overlap must be positive"
        elif args.max_frame_size < 0:
            error = "--max-frame-size must be non-negative"
        elif args.colmap_threads < 1:
            error = "--colmap-threads must be positive"
    if error is not None:
        print(f"error: {error}", file=sys.stderr)
        return 2

    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        print(f"error: input not found: {input_path}", file=sys.stderr)
        return 1

    mode = resolve_mode(input_path, args.mode)
    if mode == "video" and not input_path.is_file():
        print(f"error: video input is not a file: {input_path}", file=sys.stderr)
        return 1

    tic = time.time()
    try:
        if mode == "video":
            workspace = (
                args.workspace.expanduser().resolve()
                if args.workspace is not None
                else input_path.parent / f"{input_path.stem}_colmap"
            )
            image_dir = workspace / "raw_images"
            print(f"Video:     {input_path}")
            print(f"Workspace: {workspace}")
            extract_frames(
                input_path,
                image_dir,
                target_fps=args.fps,
                min_sharpness=args.min_sharpness,
                max_frame_size=args.max_frame_size,
            )
            dataset_dir = run_colmap_pipeline(
                workspace,
                image_dir,
                camera_model=args.camera_model,
                camera_params=args.camera_params,
                overlap=args.overlap,
                vocab_tree=args.vocab_tree,
                num_threads=args.colmap_threads,
            )
            print(f"Undistorted COLMAP dataset: {dataset_dir}", flush=True)
        else:
            dataset_dir = input_path

        run_training(dataset_dir, args.output, args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError, ImportError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Done in {time.time() - tic:.1f}s: {args.output.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
