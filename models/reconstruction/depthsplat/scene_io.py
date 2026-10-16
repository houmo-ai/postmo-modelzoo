# Copyright 2026 HOUMO AI
#
# File: scene_io.py
# Description:
#   Shared scene loading and backend inference for the DepthSplat demo and
#   render evaluation.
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
"""Load re10k scenes and run a DepthSplat backend.

Backends are the float ONNX, the quantized HMONNX and the compiled HMM. The
model paths are module globals so callers can point them at a variant.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
ONNX_PATH = SCRIPT_DIR / "depthsplat_2v_256x256.onnx"
HMONNX_PATH = (
    SCRIPT_DIR / "output_2v" / "xh2" / "hmquant" / "hmquant_depthsplat_2v_with_act.onnx"
)
HMM_PATH = SCRIPT_DIR / "output_2v" / "xh2" / "depthsplat_2v_xh2_b2_2core_O2.hmm"
CHUNK_DIR = SCRIPT_DIR / "data" / "re10k_torch_test"


def convert_poses(poses: np.ndarray):
    """cameras (N,18) -> c2w extrinsics (N,4,4), normalized intrinsics (N,3,3)."""
    n = poses.shape[0]
    intrinsics = np.tile(np.eye(3, dtype=np.float32), (n, 1, 1))
    fx, fy, cx, cy = poses[:, :4].T
    intrinsics[:, 0, 0] = fx
    intrinsics[:, 1, 1] = fy
    intrinsics[:, 0, 2] = cx
    intrinsics[:, 1, 2] = cy
    w2c = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    w2c[:, :3] = poses[:, 6:].reshape(n, 3, 4)
    return np.linalg.inv(w2c).astype(np.float32), intrinsics


def convert_images(jpegs: list) -> np.ndarray:
    """JPEG bytes -> (N,3,H,W) float [0,1]."""
    imgs = [
        np.asarray(Image.open(BytesIO(j.numpy().tobytes()))).astype(np.float32) / 255
        for j in jpegs
    ]
    return np.stack(imgs).transpose(0, 3, 1, 2)


def rescale_and_crop(image: np.ndarray, intrinsics: np.ndarray, shape):
    h_in, w_in = image.shape[-2:]
    h_out, w_out = shape
    scale = max(h_out / h_in, w_out / w_in)
    h_scaled, w_scaled = round(h_in * scale), round(w_in * scale)
    out = []
    for img in image:
        img = (img.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
        img = (
            np.asarray(Image.fromarray(img).resize((w_scaled, h_scaled), Image.LANCZOS))
            / 255
        )
        out.append(img)
    img = np.stack(out)
    row, col = (h_scaled - h_out) // 2, (w_scaled - w_out) // 2
    img = img[:, row : row + h_out, col : col + w_out]
    K = intrinsics.copy()
    K[..., 0, 0] *= w_scaled / w_out
    K[..., 1, 1] *= h_scaled / h_out
    return np.ascontiguousarray(img.transpose(0, 3, 1, 2), dtype=np.float32), K


def run_onnx(image, intrinsics, extrinsics, device):
    del device
    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    return dict(
        zip(
            [x.name for x in sess.get_outputs()],
            sess.run(
                None,
                {"image": image, "intrinsics": intrinsics, "extrinsics": extrinsics},
            ),
        )
    )


def run_hmonnx(image, intrinsics, extrinsics, device):
    from hmatc.infer.hmonnx_infer import HmonnxInfer

    session = HmonnxInfer()
    session.device = f"cuda:{device}"
    session.load(str(HMONNX_PATH))
    return session.run(
        {
            "image": image.astype(np.float16),
            "intrinsics": intrinsics.astype(np.float16),
            "extrinsics": extrinsics.astype(np.float16),
        }
    )


def run_hmm(image, intrinsics, extrinsics, device):
    import tcim_lite

    engine = _hmm_engine(device)
    for name, value in {
        "image": image.astype(np.float16),
        "intrinsics": intrinsics.astype(np.float16),
        "extrinsics": extrinsics.astype(np.float16),
    }.items():
        engine.set_input(name, np.ascontiguousarray(value))
    engine.run()
    engine.sync()
    outs = {}
    for idx in range(engine.get_num_outputs()):
        name = engine.get_output_name(idx)
        if name.endswith(".bin"):
            continue
        outs[name] = np.ascontiguousarray(
            engine.get_output(name).cast(np.float32).numpy()
        )
    return outs


_HMM_ENGINES = {}


def _hmm_engine(device):
    """Load the compiled model once per device and reuse it across scenes."""
    import tcim_lite

    engine = _HMM_ENGINES.get((HMM_PATH, device))
    if engine is None:
        dm = tcim_lite.runtime.DevManager([device], backend_name="Xh2HalBackend")
        engine = tcim_lite.runtime.load(
            str(HMM_PATH),
            option=tcim_lite.runtime.Option(tcim_lite.runtime.WeightManager(dm)),
        )
        _HMM_ENGINES[(HMM_PATH, device)] = engine
    return engine


BACKENDS = {"onnx": run_onnx, "hmonnx": run_hmonnx, "hmm": run_hmm}
