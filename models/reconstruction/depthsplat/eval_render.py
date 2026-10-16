# Copyright 2026 HOUMO AI
#
# File: eval_render.py
# Description:
#   Render PSNR of a DepthSplat backend against the re10k test set.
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
"""Render PSNR on data/re10k_torch_test against the official eval index.

Gaussians come from one backend (float ONNX, quantized HMONNX or compiled HMM)
and are splatted with the upstream CUDA rasterizer. PSNR is computed on uint8
before any video encode, accumulated over every target view, and reported
against the dataset ground truth. Resumable: rerunning continues from the json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
import scene_io

VARIANTS = {
    "2v": {
        "index": SCRIPT_DIR / "data" / "evaluation_index_re10k.json",
        "views": 2,
        "shape": (256, 256),
        "near": 0.5,
        "far": 100.0,
        "onnx": SCRIPT_DIR / "depthsplat_2v_256x256.onnx",
        "hmonnx": SCRIPT_DIR
        / "output_2v"
        / "xh2"
        / "hmquant"
        / "hmquant_depthsplat_2v_with_act.onnx",
        "hmm": SCRIPT_DIR / "output_2v" / "xh2" / "depthsplat_2v_xh2_b2_2core_O2.hmm",
    },
    "6v": {
        "index": SCRIPT_DIR / "data" / "re10k_ctx_6v_video.json",
        "views": 6,
        "shape": (512, 960),
        "near": 0.5,
        "far": 200.0,
        "onnx": SCRIPT_DIR / "depthsplat_6v_512x960.onnx",
        "hmonnx": SCRIPT_DIR
        / "output_6v"
        / "xh2"
        / "hmquant"
        / "hmquant_depthsplat_6v_with_act.onnx",
        "hmm": SCRIPT_DIR / "output_6v" / "xh2" / "depthsplat_6v_xh2_b6_2core_O2.hmm",
    },
}
CHUNK = 4  # target views per rasterizer call


def gaussians_of(outs):
    return {
        "means": torch.from_numpy(np.ascontiguousarray(outs["means"])),
        "covariances": torch.from_numpy(np.ascontiguousarray(outs["covariances"])),
        "harmonics": torch.from_numpy(np.ascontiguousarray(outs["harmonics"])),
        "opacities": torch.from_numpy(np.ascontiguousarray(outs["opac_out"])),
    }


def render_frames(gaussians, device, tgt_K, tgt_ext, shape, near, far, show_progress=False):
    from render_gaussians import render_cuda

    n = tgt_ext.shape[0]
    g = {k: v.to(device) for k, v in gaussians.items()}
    frames = []
    report_every = max(CHUNK, (n + 9) // 10)
    next_report = report_every
    with torch.no_grad():
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            v = end - start
            color = render_cuda(
                torch.from_numpy(tgt_ext[start:end]).to(device),
                torch.from_numpy(tgt_K[start:end]).to(device),
                torch.full((v,), near, device=device),
                torch.full((v,), far, device=device),
                shape,
                torch.zeros(v, 3, device=device),
                g["means"].expand(v, -1, -1),
                g["covariances"].expand(v, -1, -1, -1),
                g["harmonics"].expand(v, -1, -1, -1),
                g["opacities"].expand(v, -1),
            )
            frames.append(
                (color.clamp(0, 1) * 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            if show_progress and (end >= next_report or end == n):
                print(f"  Rendering: {end}/{n} views", flush=True)
                next_report = end + report_every
    return np.concatenate(frames)


def psnr_acc(pred, gt, acc):
    delta = pred.astype(np.float64) - gt.astype(np.float64)
    acc["sse"] += float(np.sum(delta**2))
    acc["n"] += delta.size


def db(acc):
    return 20 * math.log10(255.0 / max((acc["sse"] / acc["n"]) ** 0.5, 1e-12))


def scene_inputs(scene, ctx, tgt, shape):
    extrinsics, intrinsics = scene_io.convert_poses(scene["cameras"].numpy())
    ctx_img, ctx_K = scene_io.rescale_and_crop(
        scene_io.convert_images([scene["images"][i] for i in ctx]),
        intrinsics[ctx],
        shape,
    )
    tgt_img, tgt_K = scene_io.rescale_and_crop(
        scene_io.convert_images([scene["images"][i] for i in tgt]),
        intrinsics[tgt],
        shape,
    )
    return ctx_img, ctx_K, extrinsics[ctx], tgt_img, tgt_K, extrinsics[tgt]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="2v")
    parser.add_argument("--backend", choices=("onnx", "hmonnx", "hmm"), default="hmm")
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        choices=(0, 1),
        default=0,
        help="GPU ID for hmonnx or M50 device ID for hmm",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="maximum number of scenes; 0 for all"
    )
    parser.add_argument(
        "--output", type=Path, help="result JSON path; defaults to variant and backend"
    )
    args = parser.parse_args()

    cfg = VARIANTS[args.variant]
    scene_io.ONNX_PATH, scene_io.HMONNX_PATH, scene_io.HMM_PATH = (
        cfg["onnx"],
        cfg["hmonnx"],
        cfg["hmm"],
    )
    run = scene_io.BACKENDS[args.backend]
    out = args.output or SCRIPT_DIR / f"eval_{args.variant}_{args.backend}.json"
    index = json.loads(cfg["index"].read_text())
    device = "CPU" if args.backend == "onnx" else str(args.device)
    print(f"DepthSplat {args.variant}: backend={args.backend}, device={device}", flush=True)
    print(f"Model: {cfg[args.backend]}", flush=True)
    print(f"Evaluation index: {cfg['index']}", flush=True)
    print(f"Results: {out}; rendering device: default CUDA GPU", flush=True)
    total_start = time.perf_counter()

    acc = {"sse": 0.0, "n": 0}
    scenes = views = skipped = 0
    done = set()
    if out.exists():
        prev = json.loads(out.read_text())
        acc, scenes, views, skipped = (
            prev["acc"],
            prev["scenes"],
            prev["views"],
            prev["skipped"],
        )
        done = set(prev["done"])
        print(f"Resuming: {scenes} scenes, {views} views already evaluated", flush=True)

    for chunk in sorted(scene_io.CHUNK_DIR.glob("*.torch")):
        print(f"Loading data chunk: {chunk.name}", flush=True)
        for scene in torch.load(chunk, weights_only=False):
            key = scene["key"]
            if key in done:
                continue
            entry = index.get(key)
            if not entry or not entry.get("target"):
                skipped += 1
                done.add(key)
                continue
            print(
                f"[{scenes + 1}] Scene {key}: {len(entry['context'])} context views, "
                f"{len(entry['target'])} target views", flush=True
            )
            start = time.perf_counter()
            print("  Preparing inputs...", flush=True)
            ctx_img, ctx_K, ctx_ext, tgt_img, tgt_K, tgt_ext = scene_inputs(
                scene, entry["context"], entry["target"], cfg["shape"]
            )
            print(f"  Inputs ready in {time.perf_counter() - start:.2f}s", flush=True)
            start = time.perf_counter()
            print("  Loading model and running inference...", flush=True)
            outs = run(
                ctx_img,
                ctx_K.astype(np.float32),
                ctx_ext.astype(np.float32),
                args.device,
            )
            print(f"  Inference completed in {time.perf_counter() - start:.2f}s", flush=True)
            start = time.perf_counter()
            print("  Rendering target views...", flush=True)
            frames = render_frames(
                gaussians_of(outs),
                "cuda",
                tgt_K,
                tgt_ext,
                cfg["shape"],
                cfg["near"],
                cfg["far"],
                show_progress=True,
            )
            print(f"  Rendering completed in {time.perf_counter() - start:.2f}s", flush=True)
            gt = (np.clip(tgt_img.transpose(0, 2, 3, 1), 0, 1) * 255).astype(np.uint8)
            psnr_acc(frames, gt, acc)
            scenes += 1
            views += len(entry["target"])
            done.add(key)
            print(
                f"[{scenes}] {key} views {len(entry['target'])} | "
                f"{args.backend}/gt {db(acc):.2f} dB | "
                f"elapsed {time.perf_counter() - total_start:.2f}s",
                flush=True,
            )
            out.write_text(
                json.dumps(
                    {
                        "variant": args.variant,
                        "backend": args.backend,
                        "scenes": scenes,
                        "views": views,
                        "skipped": skipped,
                        "acc": acc,
                        "psnr": db(acc),
                        "done": sorted(done),
                    },
                    indent=1,
                )
            )
            if args.limit and scenes >= args.limit:
                print(f"stopped at limit {args.limit}", flush=True)
                return 0
    print(
        f"done {scenes} scenes {views} views, {args.backend}/gt {db(acc):.2f} dB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
