# Copyright 2026 HOUMO AI
#
# File: demo.py
# Description:
#   DepthSplat demo: visualize Gaussian outputs, optionally render a video.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""DepthSplat demo over the re10k test set.

Visualizes context images and predicted Gaussian attributes as PNG images.
Optionally renders target views to MP4 using the CUDA rasterizer.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import eval_render
import scene_io

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "vis_onnx"
FPS = 30
C0 = 0.28209479177387814


def iter_scenes(limit: int, cfg: dict):
    """Yield (key, context images, intrinsics, extrinsics, scene, target indices)."""
    index = json.loads(cfg["index"].read_text())
    found = 0
    for chunk in sorted(scene_io.CHUNK_DIR.glob("*.torch")):
        print(f"Loading data chunk: {chunk.name}", flush=True)
        for scene in torch.load(chunk, weights_only=False):
            entry = index.get(scene["key"])
            if not entry or not entry.get("target"):
                continue
            ctx = entry["context"]
            ctx_img, ctx_K, ctx_ext, _, _, _ = eval_render.scene_inputs(
                scene, ctx, ctx[:1], cfg["shape"]
            )
            yield scene["key"], ctx_img, ctx_K, ctx_ext, scene, entry["target"]
            found += 1
            if found >= limit:
                return


def render_targets(gaussians, scene, target, cfg):
    """Render the target views in index order, one chunk of frames at a time."""
    frames = []
    total = len(target)
    report_every = max(eval_render.CHUNK, (total + 9) // 10)
    next_report = report_every
    for start in range(0, len(target), eval_render.CHUNK):
        tgt = target[start : start + eval_render.CHUNK]
        _, _, _, _, tgt_K, tgt_ext = eval_render.scene_inputs(
            scene, tgt[:1], tgt, cfg["shape"]
        )
        frames.append(
            eval_render.render_frames(
                gaussians, "cuda", tgt_K, tgt_ext, cfg["shape"], cfg["near"], cfg["far"]
            )
        )
        done = min(start + len(tgt), total)
        if done >= next_report or done == total:
            print(f"  Rendering: {done}/{total} frames", flush=True)
            next_report = done + report_every
    return np.concatenate(frames)


def write_image(image: np.ndarray, outs: dict, path: Path) -> None:
    """Save one row per context view: RGB, world-space mean norm, opacity, SH color."""
    views, _, height, width = image.shape
    means = outs["means"].reshape(views, height, width, 3)
    opacity = outs["opac_out"].reshape(views, height, width)
    harmonics = outs["harmonics"].reshape(views, height, width, 3, -1)
    cell_w, cell_h, label_h = 240, 128, 20
    canvas = Image.new("RGB", (4 * cell_w, views * (cell_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for view in range(views):
        depth = np.linalg.norm(means[view].astype(np.float32), axis=-1)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        scale = max(float(np.percentile(depth, 99)), 1e-8)
        depth = np.clip(depth / scale, 0, 1)
        color = np.clip(0.5 + C0 * harmonics[view, ..., 0].astype(np.float32), 0, 1)
        panels = (image[view].transpose(1, 2, 0), depth, opacity[view], color)
        for col, (panel, title) in enumerate(zip(panels, ("Input", "|mean|", "Opacity", "SH color"))):
            pixels = (np.clip(np.nan_to_num(panel), 0, 1) * 255).astype(np.uint8)
            tile = Image.fromarray(pixels).convert("RGB").resize((cell_w, cell_h), Image.Resampling.BILINEAR)
            x, y = col * cell_w, view * (cell_h + label_h)
            canvas.paste(tile, (x, y + label_h))
            draw.text((x + 4, y + 3), f"View {view}: {title}", fill="black")
    path.parent.mkdir(exist_ok=True, parents=True)
    canvas.save(path)


def write_video(frames: np.ndarray, path: Path) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{frames.shape[2]}x{frames.shape[1]}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(path),
        ],
        input=np.ascontiguousarray(frames).tobytes(),
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(eval_render.VARIANTS), default="2v")
    parser.add_argument("--backend", choices=("onnx", "hmonnx", "hmm"), default="hmm")
    parser.add_argument("--video", action="store_true", help="also render target views to video (requires CUDA rasterizer and ffmpeg)")
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        choices=(0, 1),
        default=0,
        help="GPU ID for hmonnx or M50 device ID for hmm",
    )
    parser.add_argument("--num-scenes", type=int, default=1)
    parser.add_argument("--data_dir", "--data-dir", type=Path, help="directory containing the test index and re10k_torch_test")
    parser.add_argument(
        "--onnx",
        type=Path,
        help="float ONNX path; defaults to the variant model beside this example",
    )
    parser.add_argument(
        "--hmonnx",
        type=Path,
        help="quantized HMONNX path; defaults to output_<variant>/<target>/hmquant",
    )
    parser.add_argument(
        "--hmm",
        type=Path,
        help="compiled HMM path; defaults to output_<variant>/<target> below this example",
    )
    args = parser.parse_args()
    cfg = eval_render.VARIANTS[args.variant].copy()
    if args.data_dir is not None:
        cfg["index"] = args.data_dir / cfg["index"].name
        scene_io.CHUNK_DIR = args.data_dir / "re10k_torch_test"
    scene_io.ONNX_PATH = Path(args.onnx) if args.onnx else cfg["onnx"]
    scene_io.HMONNX_PATH = Path(args.hmonnx) if args.hmonnx else cfg["hmonnx"]
    scene_io.HMM_PATH = Path(args.hmm) if args.hmm else cfg["hmm"]
    run = scene_io.BACKENDS[args.backend]
    model_path = cfg[args.backend]
    device = "CPU" if args.backend == "onnx" else f"{args.device}"
    print(f"DepthSplat {args.variant}: backend={args.backend}, device={device}", flush=True)
    print(f"Model: {model_path}", flush=True)
    print(f"Evaluation index: {cfg['index']}", flush=True)
    print(f"Requested scenes: {args.num_scenes}", flush=True)
    total_start = time.perf_counter()
    scene_count = 0
    for idx, (key, image, intrinsics, extrinsics, scene, target) in enumerate(
        iter_scenes(args.num_scenes, cfg)
    ):
        scene_count += 1
        print(
            f"[{idx + 1}] Scene {key}: {image.shape[0]} context views, "
            f"{len(target)} target views", flush=True
        )
        start = time.perf_counter()
        print("  Loading model and running inference...", flush=True)
        outs = run(
            image,
            intrinsics.astype(np.float32),
            extrinsics.astype(np.float32),
            args.device,
        )
        print(f"  Inference completed in {time.perf_counter() - start:.2f}s", flush=True)
        out_path = OUT_DIR / f"gaussians_{args.variant}_{idx}.png"
        print(f"  Saving image: {out_path}", flush=True)
        write_image(image, outs, out_path)
        if args.video:
            start = time.perf_counter()
            print("  Rendering target views on default CUDA GPU...", flush=True)
            frames = render_targets(eval_render.gaussians_of(outs), scene, target, cfg)
            print(f"  Rendering completed in {time.perf_counter() - start:.2f}s", flush=True)
            video_path = OUT_DIR / f"render_{args.variant}_{idx}.mp4"
            start = time.perf_counter()
            print(f"  Encoding video: {video_path}", flush=True)
            write_video(frames, video_path)
            print(
                f"  Video completed: {len(frames)} frames in {time.perf_counter() - start:.2f}s",
                flush=True,
            )
    print(f"Completed {scene_count} scenes in {time.perf_counter() - total_start:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
