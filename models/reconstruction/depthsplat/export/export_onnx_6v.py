#!/usr/bin/env python3
"""Export the 6-view 512x960 DepthSplat encoder, then expand the geometry MatMuls.

Does not touch the 2-view export (export_onnx2.py).

The depthsplat source tree is kept byte-for-byte identical to upstream.
Everything the ONNX exporter cannot ingest (e3nn's complex matrix_exp,
linalg.inv, aten::inverse, torch.atan2, and the einsum in the SH rotation)
is replaced at runtime by the install_* monkeypatches below; none of them
edits a project file.

After export, the ten small geometry MatMuls on the camera-reprojection
path (K = 3 or 4) are rewritten as Slice + Mul + Add. Their w8a8 error is
amplified by the following GridSample, and the expanded form quantizes as
plain elementwise ops. The rewrite is exact in float32.

Graph contract:
    inputs:
        image      [6, 3, H, W]  float32, RGB in [0, 1], two context views
        intrinsics [6, 3, 3]     float32, normalized (row0 / W, row1 / H)
        extrinsics [6, 4, 4]     float32, camera-to-world (OpenCV convention)
    outputs:
        means       [1, 6*H*W, 3] gaussian means (world space)
        opacities   [1, 6*H*W]
        covariances [1, 6*H*W, 3, 3]
        harmonics   [1, 6*H*W, 3, d_sh]

near/far come from the 6v render config (0.5 / 200.0) and are baked in
as constants. Gaussian-splatting rendering stays outside the graph.

Run:
    conda activate xh2
    python export_onnx.py
"""

from __future__ import annotations

import argparse
import textwrap
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DEPTHSPLAT_DIR = SCRIPT_DIR / "depthsplat"
sys.path.insert(0, str(DEPTHSPLAT_DIR))

from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
from src.model.encoder.encoder_depthsplat import (
    EncoderDepthSplat,
    EncoderDepthSplatCfg,
)
from src.model.encoder.visualization.encoder_visualizer_depthsplat_cfg import (
    EncoderVisualizerDepthSplatCfg,
)

DEFAULT_CKPT = (
    SCRIPT_DIR
    / "pretrained"
    / "depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth"
)

# Official 6-view render script (depthsplat/README.md) + dl3dv.yaml.
# Distinct from the 2-view 256x256 export in export_onnx2.py.
NUM_VIEWS = 6
IMAGE_HW = (512, 960)
NEAR = 0.5
FAR = 200.0
VIT_TYPE = "vitb"
GAUSSIAN_SCALE_MAX = 0.1
NUM_SCALES = 2
UPSAMPLE_FACTOR = 4
LOWEST_FEATURE_RESOLUTION = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR.parent / "depthsplat_6v_512x960.onnx",
    )
    return parser.parse_args()


def _matmul_3x3(a, b):
    """Expand per-pixel 3x3 products without a large batched MatMul."""
    return (
        a[..., :, 0:1] * b[..., 0:1, :]
        + a[..., :, 1:2] * b[..., 1:2, :]
        + a[..., :, 2:3] * b[..., 2:3, :]
    )


def install_traceable_neighbors() -> None:
    """Replace cdist+argsort so TopK's K is a python int, not a Shape.

    ONNX Runtime rejects the traced form: K is Shape(camera_centers)[-1], which
    is not a rank-1 constant of size 1. V=6 and local_mv_match=2 are fixed, so
    K is always 3. Pairwise squared distance matches cdist(p=2) ordering.
    """
    import src.model.encoder.encoder_depthsplat as enc

    src = (
        Path(__file__).resolve().parent
        / "depthsplat/src/model/encoder/encoder_depthsplat.py"
    ).read_text()
    start = src.index("    def forward(")
    body = textwrap.dedent(src[start:])
    old = (
        "cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)\n"
        "            cameras_dist_index = torch.argsort(cameras_dist_matrix)\n"
        "\n"
        "            cameras_dist_index = cameras_dist_index[:, :, :(self.cfg.local_mv_match + 1)]"
    )
    new = (
        "delta = xyzs[:, :, None, :] - xyzs[:, None, :, :]\n"
        "            dist = (delta * delta).sum(-1)\n"
        "            cameras_dist_index = torch.topk(\n"
        "                dist, k=self.cfg.local_mv_match + 1, largest=False, dim=-1\n"
        "            ).indices"
    )
    if old not in body:
        raise RuntimeError("neighbor block not found in encoder forward")
    import torch.nn.functional as F
    from einops import rearrange, repeat
    from src.geometry.projection import sample_image_grid
    from src.model.types import Gaussians

    ns = {
        "torch": torch,
        "F": F,
        "rearrange": rearrange,
        "repeat": repeat,
        "sample_image_grid": sample_image_grid,
        "Gaussians": Gaussians,
    }
    exec("from typing import Optional\n" + body.replace(old, new, 1), ns)
    enc.EncoderDepthSplat.forward = ns["forward"]


def install_elementwise_covariance() -> None:
    """Redo the adapter's covariance with elementwise 3x3 products.

    The upstream forward builds the covariance with two per-gaussian matmul
    chains: R @ diag(s^2) @ R^T inside build_covariance, then C @ cov @ C^T to
    rotate it into world space. Both batch over every gaussian and cannot be
    launched by the quantized matmul. This reimplements that whole block with
    the per-pixel rotation kept intact — an earlier attempt sliced out one
    pixel's rotation and reused it for the whole camera, which dropped the
    covariance cosine to 0.44. The elementwise form agrees with the original to
    1e-6, and everything else in the forward (scales, quaternions, spherical
    harmonics, means) is left untouched.
    """
    import src.model.encoder.common.gaussian_adapter as adapter

    def forward(
        self,
        extrinsics,
        intrinsics,
        coordinates,
        depths,
        opacities,
        raw_gaussians,
        image_shape,
        eps=1e-8,
        point_cloud=None,
        input_images=None,
    ):
        scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)
        scales = torch.clamp(
            torch.nn.functional.softplus(scales - 4.0),
            min=self.cfg.gaussian_scale_min,
            max=self.cfg.gaussian_scale_max,
        )
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

        sh = adapter.rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask
        if input_images is not None:
            imgs = adapter.rearrange(input_images, "b v c h w -> b v (h w) () () c")
            sh = sh.clone()
            sh[..., 0] = sh[..., 0] + adapter.RGB2SH(imgs)

        # upstream layout: [b, v, r, srf, spp, k]. srf and spp are size 1.
        bdim, v, pix = scales.shape[0], scales.shape[1], scales.shape[2]
        from src.model.encoder.common.gaussians import quaternion_to_matrix

        quat = rotations.reshape(bdim, v, pix, 4)
        R = quaternion_to_matrix(quat)  # [b, v, pix, 3, 3]
        s2 = (scales.reshape(bdim, v, pix, 3) ** 2).unsqueeze(-2)
        cov = _matmul_3x3(R * s2, R.transpose(-1, -2))  # R @ diag(s^2) @ R^T

        # c2w is per camera; broadcasting it over pixels is the upstream matmul.
        c2w = (
            extrinsics[..., :3, :3].reshape(bdim, v, 1, 3, 3).expand(bdim, v, pix, 3, 3)
        )
        cov = _matmul_3x3(_matmul_3x3(c2w, cov), c2w.transpose(-1, -2))

        from src.geometry.projection import get_world_rays

        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        means = origins + directions * depths[..., None]

        return adapter.Gaussians(
            means=means,
            covariances=cov.reshape(bdim, v, pix, 1, 1, 3, 3),
            harmonics=adapter.rotate_sh(sh, extrinsics[..., :3, :3][..., None, :, :]),
            opacities=opacities,
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
        )

    adapter.GaussianAdapter.forward = forward


def install_real_wigner_d() -> None:
    """Replace e3nn's wigner_D with a closed-form real equivalent.

    e3nn computes wigner_D with torch.matrix_exp, which traces into complex
    ATen ops the ONNX exporter rejects ("Unknown number type: complex"). The
    generators are real skew matrices with eigenvalues 0, ±i·k, so exp(θA)
    has a Cayley-Hamilton closed form; verified against e3nn to <1e-5 for
    degrees 1-2 (degree 0 is identity). Euler angles are turned into (sin, cos)
    analytically instead of via atan2 — atan2 has no XH2 mapping and the
    exporter's Div-based decomposition yields NaN at atan2(0, 0) (identity
    rotation); only (sin, cos) ever feed the generator exponential.
    """
    from e3nn.o3 import so3_generators
    import src.misc.sh_rotation as sh_rotation

    gen = {degree: so3_generators(degree).to(torch.float32) for degree in (0, 1, 2)}

    def exp_generator(
        a: torch.Tensor, s: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        n = a.shape[-1]
        s = s[..., None, None]
        c = c[..., None, None]
        if n == 1:  # degree 0: zero generator, exp is identity
            # Keep s/c's batch dims so downstream einsums see matching dims.
            return torch.ones_like(s * a)
        a2 = a @ a
        if n == 3:  # degree 1
            eye = eye_n(s, 3)
            return eye + s * a + (1 - c) * a2
        a3 = a2 @ a
        a4 = a2 @ a2
        eye = eye_n(s, 5)
        return (
            eye
            + s * (4 - c) / 3 * a
            + (1 - c + (c - 1) ** 2 / 6) * a2
            + s * (1 - c) / 3 * a3
            + (c - 1) ** 2 / 6 * a4
        )

    def rot_x(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                torch.stack([c * 0 + 1, s * 0, s * 0], -1),
                torch.stack([s * 0, c, -s], -1),
                torch.stack([s * 0, s, c], -1),
            ],
            -2,
        )

    def rot_y(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                torch.stack([c, s * 0, s], -1),
                torch.stack([s * 0, c * 0 + 1, s * 0], -1),
                torch.stack([-s, s * 0, c], -1),
            ],
            -2,
        )

    def angles_sin_cos(R: torch.Tensor):
        """(sin, cos) of e3nn's Euler angles, computed without atan2.

        alpha = atan2(v0, v2) with r = sqrt(v0^2 + v2^2) becomes (v0/r, v2/r);
        the r == 0 guard matches torch.atan2(0, 0) = 0 (sin 0, cos 1).
        """
        F = torch.nn.functional
        x = R @ R.new_tensor([0.0, 1.0, 0.0])
        x = F.normalize(x, p=2, dim=-1).clamp(-1, 1)
        r = torch.sqrt(x[..., 0] ** 2 + x[..., 2] ** 2)
        r_safe = torch.where(r > 1e-12, r, torch.ones_like(r))
        sa = torch.where(r > 1e-12, x[..., 0] / r_safe, torch.zeros_like(r))
        ca = torch.where(r > 1e-12, x[..., 2] / r_safe, torch.ones_like(r))
        sb = torch.sqrt(1.0 - x[..., 1] ** 2)
        cb = x[..., 1]
        # Same gamma as e3nn: strip alpha/beta from R, read the residual angle.
        M = rot_y(sa, ca) @ rot_x(sb, cb)
        Mp = M.transpose(-1, -2) @ R
        u = Mp[..., 0, 2]
        w = Mp[..., 0, 0]
        t = torch.sqrt(u**2 + w**2)
        t_safe = torch.where(t > 1e-12, t, torch.ones_like(t))
        sg = torch.where(t > 1e-12, u / t_safe, torch.zeros_like(t))
        cg = torch.where(t > 1e-12, w / t_safe, torch.ones_like(t))
        return (sa, ca), (sb, cb), (sg, cg)

    def eye_n(ref: torch.Tensor, n: int) -> torch.Tensor:
        # torch.eye traces to EyeLike, which the ONNX exporter lowers to
        # ScatterND. ScatterND has no XH2 mapping, so build the identity from
        # scalar arithmetic instead.
        base = ref.reshape(-1)[:1] * 0
        one = base + 1
        rows = [
            torch.stack([(one if i == j else base) for j in range(n)], -1)
            for i in range(n)
        ]
        eye = torch.stack(rows, -2)
        return eye.reshape(1, n, n).contiguous()

    def matmul_broadcast_free(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # (..., m, k) @ (..., k, n) via mul + sum: the batch (2*H*W*3 after the
        # pixel expansion) exceeds the CUDA grid-y limit of 65535 in the xh2a
        # triton batched gemm. Batch dims are collapsed so the rank-(m*k*n)
        # product stays within the XH2 rank limit of 8.
        lead = a.shape[:-2]
        batch = 1
        for d in lead:
            batch *= d
        a2 = a.reshape(batch, a.shape[-2], a.shape[-1])
        b2 = b.reshape(batch, b.shape[-2], b.shape[-1])
        out = torch.sum(a2[..., :, :, None] * b2[..., None, :, :], dim=-2)
        return out.reshape(*lead, out.shape[-2], out.shape[-1])

    def wigner_d_real(degree: int, sc_alpha, sc_beta, sc_gamma) -> torch.Tensor:
        # sc_* are (sin, cos) tuples with shared batch dims. The generator
        # exponentials are batched over cameras only: expanding the identity to
        # the pixel axes traces to a rank-9 Expand the compiler rejects.
        device = sc_alpha[0].device
        gen_local = [g.to(device) for g in gen[degree]]
        x = gen_local
        lead = sc_alpha[0].shape[:2]
        flat = tuple(d for d in sc_alpha[0].shape[2:] if d != 1)

        def squeeze_sc(sc):
            return sc[0].reshape(*lead, *flat), sc[1].reshape(*lead, *flat)

        return matmul_broadcast_free(
            matmul_broadcast_free(
                exp_generator(x[1], *squeeze_sc(sc_alpha)),
                exp_generator(x[0], *squeeze_sc(sc_beta)),
            ),
            exp_generator(x[1], *squeeze_sc(sc_gamma)),
        )

    sh_rotation.wigner_D = wigner_d_real
    sh_rotation.angles_sin_cos = angles_sin_cos


def precache_dinov2(vit_type: str) -> None:
    """Download the DINOv2 hub repo once so the encoder init does not prompt."""
    torch.hub.load("facebookresearch/dinov2", f"dinov2_{vit_type}14", trust_repo=True)


def disable_gradient_checkpointing() -> None:
    """Bypass the UNet's hard-coded custom gradient checkpointing.

    The custom CheckpointFunction autograd function is a training-memory
    optimization and fails under ONNX tracing; its output equals a direct
    call, so route checkpoint() straight to the wrapped function.
    """
    from src.model.encoder.unimatch.ldm_unet import util as ldm_util
    from src.model.encoder.unimatch.ldm_unet import unet as ldm_unet

    def no_checkpoint(func, inputs, params, flag):
        return func(*inputs)

    ldm_util.checkpoint = no_checkpoint
    ldm_unet.checkpoint = no_checkpoint


def install_real_inverse() -> None:
    """Replace Tensor.inverse with closed-form implementations.

    aten::inverse has no ONNX opset-17 mapping. The traced graph only inverts
    small matrices: 2x2 intrinsics blocks, 3x3 intrinsics and 4x4 rigid
    camera-to-world extrinsics, all of which have closed forms.
    """

    original_linalg_inv = torch.linalg.inv

    def inverse(self):
        if not torch.is_tensor(self) or self.shape[-1] not in (2, 3, 4):
            return original_linalg_inv(self)
        n = self.shape[-1]
        if n == 2:
            a = self[..., 0:1, 0:1]
            b = self[..., 0:1, 1:2]
            c = self[..., 1:2, 0:1]
            d = self[..., 1:2, 1:2]
            det = a * d - b * c
            return torch.cat([d, -b, -c, a], dim=-1).view(*self.shape[:-2], 2, 2) / det
        if n == 3:
            a, b, c = self[..., 0, 0], self[..., 0, 1], self[..., 0, 2]
            d, e, f = self[..., 1, 0], self[..., 1, 1], self[..., 1, 2]
            g, h, i = self[..., 2, 0], self[..., 2, 1], self[..., 2, 2]
            det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
            adj = torch.stack(
                [
                    torch.stack([e * i - f * h, c * h - b * i, b * f - c * e], -1),
                    torch.stack([f * g - d * i, a * i - c * g, c * d - a * f], -1),
                    torch.stack([d * h - e * g, b * g - a * h, a * e - b * d], -1),
                ],
                -2,
            )
            return adj / det.unsqueeze(-1).unsqueeze(-1)
        if n == 4:
            # Rigid camera-to-world: [R|t; 0 1]^-1 = [R^T | -R^T t; 0 1].
            rot = self[..., :3, :3]
            trans = self[..., :3, 3:4]
            rot_t = rot.transpose(-1, -2)
            top = torch.cat([rot_t, -rot_t @ trans], dim=-1)
            bottom = torch.cat(
                [rot_t[..., :1, :] * 0.0, rot_t[..., :1, :1] * 0.0 + 1.0], dim=-1
            )
            return torch.cat([top, bottom], dim=-2)
        return original_linalg_inv(self)

    def inverse_wrapper(matrix, *args, **kwargs):
        return inverse(matrix)

    torch.Tensor.inverse = inverse
    torch.inverse = inverse_wrapper
    torch.linalg.inv = inverse_wrapper

    def diag_embed(self, offset: int = 0, dim1: int = -2, dim2: int = -1):
        # aten::diag_embed has no opset-17 mapping; the graph only embeds the
        # 3-element gaussian scale vector on the diagonal. torch.eye would
        # lower to ScatterND, so select the diagonal with arithmetic.
        x, y, z = self[..., 0], self[..., 1], self[..., 2]
        zero = x * 0
        return torch.stack(
            [
                torch.stack([x, zero, zero], -1),
                torch.stack([zero, y, zero], -1),
                torch.stack([zero, zero, z], -1),
            ],
            -2,
        )

    torch.Tensor.diag_embed = diag_embed


def install_broadcast_free_rotate_sh() -> None:
    """Replace rotate_sh with a mul+sum form whose wigner-D stays small.

    The SH rotation uses the camera-to-world rotation from extrinsics, so the
    wigner-D only varies per batch (2 cameras) — it is computed at (batch, 1,
    i, j) and broadcast against the per-pixel coefficients in the final Mul.
    Computing it per-pixel (the old expand_angles path) materialized constant
    tensors of shape (b, P, 1, 1, i, j), which blew up the chip compiler's IR.
    The einsum is a mul+sum instead of a MatMul: the einsum decomposition
    becomes a bmm whose batch (2*H*W*3) exceeds the CUDA grid-y limit of
    65535 in the xh2a triton gemm.
    """
    import src.misc.sh_rotation as sh_rotation
    import src.model.encoder.common.gaussian_adapter as ga_mod

    def rotate_sh(sh_coefficients, rotations):
        n = sh_coefficients.shape[-1]
        sc_alpha, sc_beta, sc_gamma = sh_rotation.angles_sin_cos(rotations)
        # wigner_D drops every size-1 axis of the rotation, so put them back
        # before broadcasting against the per-pixel coefficients. The upstream
        # layout carries three singleton axes (srf, spp, and the rotation
        # broadcast) that the flattened export layout does not.
        lead = rotations.shape[:-2]
        result = []
        for degree in range(math.isqrt(n)):
            D = sh_rotation.wigner_D(degree, sc_alpha, sc_beta, sc_gamma).type(
                sh_coefficients.dtype
            )
            D = D.reshape(*lead, D.shape[-2], D.shape[-1])
            piece = sh_coefficients[..., degree**2 : (degree + 1) ** 2]
            # D (batch, 1, i, j) * piece (batch, P, 1, j) broadcast in the Mul
            # to (batch, P, 1, i, j), then sum over j — no per-pixel D, no
            # MatMul/bmm.
            result.append(torch.sum(D * piece.unsqueeze(-2), dim=-1))
        return torch.cat(result, dim=-1)

    ga_mod.rotate_sh = rotate_sh


def install_flat_rotate_sh() -> None:
    """Replace rotate_sh with the flat-GEMM form (batch=2*v, M=pixels).

    Like install_broadcast_free_rotate_sh, but the final rotation is a MatMul
    over reshaped operands: [v, 3, P, d] @ [v, 1, d, i] — batch lands in the
    quant triton grid-y (=batch count, not batch*M) and M in grid-x, so both
    the quant dispatch and the native compiler pass.
    """
    import src.misc.sh_rotation as sh_rotation
    import src.model.encoder.common.gaussian_adapter as ga_mod

    def rotate_sh(sh_coefficients, rotations):
        shape = sh_coefficients.shape  # (b, v, P, 3, d)
        n = shape[-1]
        rotations = rotations.reshape(shape[0], shape[1], 3, 3)
        v = shape[0] * shape[1]
        pix = shape[2]
        sc_alpha, sc_beta, sc_gamma = sh_rotation.angles_sin_cos(rotations)
        result = []
        for degree in range(math.isqrt(n)):
            D = (
                sh_rotation.wigner_D(degree, sc_alpha, sc_beta, sc_gamma)
                .type(sh_coefficients.dtype)
                .reshape(v, -1, 2 * degree + 1, 2 * degree + 1)[:, 0]
            )  # [v, i, j]
            piece = sh_coefficients[..., degree**2 : (degree + 1) ** 2]
            # [v, 3, pix, j] @ [v, 1, j, i]: batch = v*3 lands in the triton
            # grid-y and pix in grid-x, the layout the cov/sh subgraphs
            # compiled to 0.999999 with. Collapsing the color axis into M
            # drops harmonics to ~0.90 on device.
            piece_t = piece.reshape(v, pix, 3, -1).permute(0, 2, 1, 3)
            out = torch.matmul(piece_t, D.transpose(-1, -2).unsqueeze(1))
            result.append(out.permute(0, 2, 1, 3).reshape(*shape[:-1], -1))
        return torch.cat(result, dim=-1)

    ga_mod.rotate_sh = rotate_sh


def install_safe_atan2() -> None:
    """Replace torch.atan2 with a decomposition that survives ONNX tracing.

    ONNX has no Atan2; the exporter rewrites atan2(y, x) as a Where over
    atan(y/x) branches, which yields NaN when x == 0 and y == 0 — e.g. the
    identity rotation inside e3nn's matrix_to_angles — while torch.atan2(0, 0)
    is defined as 0.
    """

    def atan2(y, x):
        x_safe = torch.where(x == 0, torch.ones_like(x), x)
        ratio = torch.where((x == 0) & (y == 0), torch.zeros_like(y), y / x_safe)
        base = torch.atan(ratio)
        pi = torch.full_like(base, math.pi)
        half_pi = pi / 2
        return torch.where(
            x > 0,
            base,
            torch.where(
                x < 0,
                torch.where(y >= 0, base + pi, base - pi),
                torch.where(
                    y > 0,
                    half_pi,
                    torch.where(y < 0, -half_pi, torch.zeros_like(base)),
                ),
            ),
        )

    torch.atan2 = atan2


GEOMETRY_MATMULS = {
    f"/encoder/depth_predictor/MatMul{suffix}"
    for suffix in ("", "_1", "_2", "_3", "_4", "_5", "_6", "_7", "_8", "_9")
}


def expand_geometry_matmuls(path: Path) -> int:
    """Rewrite the K=3/4 reprojection MatMuls as Slice + Mul + Add.

    Each MatMul reduces over its last axis. Slicing that axis into K pieces
    turns it into K elementwise products and K-1 additions, which is exact in
    float32 and avoids the small-K MatMul quantization error that GridSample
    amplifies. Node names are matched after ONNX export, so this runs on the
    saved graph rather than inside the torch exporter.
    """
    import onnx
    from onnx import TensorProto, helper, shape_inference

    model = onnx.load(str(path))
    inferred = shape_inference.infer_shapes(model)
    shapes = {}
    for value in (
        *inferred.graph.input,
        *inferred.graph.value_info,
        *inferred.graph.output,
    ):
        shapes[value.name] = [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param
            for dim in value.type.tensor_type.shape.dim
        ]

    constants: dict[tuple[int, int], str] = {}

    def constant(axis: int, value: int) -> str:
        key = (axis, value)
        if key not in constants:
            name = f"geometry_matmul_slice_axis_{axis}_value_{value}"
            constants[key] = name
            model.graph.initializer.append(
                helper.make_tensor(
                    name, TensorProto.INT64, [1], np.asarray([value], dtype=np.int64)
                )
            )
        return constants[key]

    steps_name = "geometry_matmul_slice_steps"
    model.graph.initializer.append(
        helper.make_tensor(
            steps_name, TensorProto.INT64, [1], np.asarray([1], dtype=np.int64)
        )
    )

    replacement_nodes = []
    rewritten = []
    for node in model.graph.node:
        if node.name not in GEOMETRY_MATMULS:
            replacement_nodes.append(node)
            continue
        x_shape = shapes.get(node.input[0])
        y_shape = shapes.get(node.input[1])
        if not x_shape or not y_shape:
            raise RuntimeError(f"missing inferred input shapes for {node.name}")
        reduction = x_shape[-1]
        if reduction not in (3, 4) or (
            isinstance(y_shape[-2], int) and y_shape[-2] != reduction
        ):
            raise RuntimeError(
                f"unexpected reduction for {node.name}: {x_shape} x {y_shape}"
            )

        prefix = node.name.strip("/").replace("/", "_").replace(".", "_") + "_expanded"
        products = []
        for index in range(reduction):
            x_part = f"{prefix}_x_{index}"
            y_part = f"{prefix}_y_{index}"
            product = f"{prefix}_product_{index}"
            replacement_nodes.extend(
                [
                    helper.make_node(
                        "Slice",
                        [
                            node.input[0],
                            constant(-1, index),
                            constant(-1, index + 1),
                            constant(0, -1),
                            steps_name,
                        ],
                        [x_part],
                        name=f"{prefix}_slice_x_{index}",
                    ),
                    helper.make_node(
                        "Slice",
                        [
                            node.input[1],
                            constant(-2, index),
                            constant(-2, index + 1),
                            constant(0, -2),
                            steps_name,
                        ],
                        [y_part],
                        name=f"{prefix}_slice_y_{index}",
                    ),
                    helper.make_node(
                        "Mul", [x_part, y_part], [product], name=f"{prefix}_mul_{index}"
                    ),
                ]
            )
            products.append(product)
        current = products[0]
        for index, product in enumerate(products[1:], start=1):
            output = (
                node.output[0]
                if index == len(products) - 1
                else f"{prefix}_sum_{index}"
            )
            replacement_nodes.append(
                helper.make_node(
                    "Add", [current, product], [output], name=f"{prefix}_add_{index}"
                )
            )
            current = output
        rewritten.append(node.name)

    missing = sorted(GEOMETRY_MATMULS - set(rewritten))
    if missing:
        raise RuntimeError(f"geometry MatMul nodes not found: {missing}")
    del model.graph.node[:]
    model.graph.node.extend(replacement_nodes)
    onnx.save(model, str(path))
    return len(rewritten)


def postprocess_onnx(path: Path) -> None:
    """Force the exported graph to float32.

    Constant folding turns python-scalar arithmetic (the 0.5 pixel offset,
    division by image size) into double constants and inserts Casts to double
    around them, which mixes dtypes at Einsum nodes. The graph is otherwise
    pure float32, so rewrite every double back to float.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    graph = model.graph

    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.DOUBLE:
            arr = numpy_helper.to_array(init)
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), init.name))

    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.DOUBLE:
                    attr.i = onnx.TensorProto.FLOAT
        if node.op_type in ("Constant", "ConstantOfShape"):
            for attr in node.attribute:
                if (
                    attr.type == onnx.AttributeProto.TENSOR
                    and attr.t.data_type == onnx.TensorProto.DOUBLE
                ):
                    arr = numpy_helper.to_array(attr.t)
                    attr.t.CopyFrom(
                        numpy_helper.from_array(arr.astype(np.float32), name="")
                    )

    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE:
            vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT

    onnx.save(model, str(path))


def build_encoder(vit_type: str) -> EncoderDepthSplat:
    cfg = EncoderDepthSplatCfg(
        name="depthsplat",
        d_feature=128,
        num_depth_candidates=128,
        num_surfaces=1,
        visualizer=EncoderVisualizerDepthSplatCfg(
            num_samples=1, min_resolution=256, export_ply=False
        ),
        gaussian_adapter=GaussianAdapterCfg(
            gaussian_scale_min=1e-10,
            gaussian_scale_max=GAUSSIAN_SCALE_MAX,
            sh_degree=2,
        ),
        gaussians_per_pixel=1,
        unimatch_weights_path=None,
        downscale_factor=4,
        shim_patch_size=4,
        multiview_trans_attn_split=2,
        costvolume_unet_feat_dim=128,
        costvolume_unet_channel_mult=[1, 1, 1],
        costvolume_unet_attn_res=[4],
        depth_unet_feat_dim=32,
        depth_unet_attn_res=[16],
        depth_unet_channel_mult=[1, 1, 1, 1, 1],
        # mv_unimatch: values verified against checkpoint shapes
        # (mv_pyramid, 2 regressors, DPTHead downsample_factor=2)
        num_scales=NUM_SCALES,
        upsample_factor=UPSAMPLE_FACTOR,
        lowest_feature_resolution=LOWEST_FEATURE_RESOLUTION,
        depth_unet_channels=128,
        grid_sample_disable_cudnn=False,
        # depthsplat color branch
        large_gaussian_head=False,
        color_large_unet=False,
        init_sh_input_img=True,
        feature_upsampler_channels=64,
        gaussian_regressor_channels=64,
        # loss config
        supervise_intermediate_depth=True,
        return_depth=True,
        # only depth
        train_depth_only=False,
        # monodepth config
        monodepth_vit_type=vit_type,
        # multi-view matching
        local_mv_match=2,
    )
    return EncoderDepthSplat(cfg)


class DepthSplatExport(torch.nn.Module):
    """Wrap encoder.forward with a fixed context for ONNX export."""

    def __init__(self, encoder: EncoderDepthSplat, near: float, far: float):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("near", torch.full((1, NUM_VIEWS), near))
        self.register_buffer("far", torch.full((1, NUM_VIEWS), far))

    def forward(
        self,
        image: torch.Tensor,  # [V, 3, H, W]
        intrinsics: torch.Tensor,  # [V, 3, 3]
        extrinsics: torch.Tensor,  # [V, 4, 4]
    ):
        context = {
            "image": image.unsqueeze(0),  # [1, V, 3, H, W]
            "intrinsics": intrinsics.unsqueeze(0),
            "extrinsics": extrinsics.unsqueeze(0),
            "near": self.near,
            "far": self.far,
        }

        out = self.encoder(context, global_step=0)
        depth = out["depths"]  # [1, 2, H, W]
        gaussians = out["gaussians"]
        return (
            gaussians.means,  # [1, 2*H*W, 3]
            gaussians.opacities,  # [1, 2*H*W]
            gaussians.covariances,  # [1, 2*H*W, 3, 3]
            gaussians.harmonics,  # [1, 2*H*W, 3, d_sh]
        )


def make_camera_pose(baseline: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Plausible normalized intrinsics and camera-to-world extrinsics.

    Translations are distinct so the v>3 neighbor cdist does not tie-break
    arbitrarily during tracing.
    """
    intrinsics = np.array(
        [[0.7, 0.0, 0.5], [0.0, 0.7, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    extrinsics = np.zeros((NUM_VIEWS, 4, 4), dtype=np.float32)
    for v in range(NUM_VIEWS):
        extrinsics[v, :3, :3] = np.eye(3, dtype=np.float32)
        extrinsics[v, 0, 3] = v * baseline
        extrinsics[v, 1, 3] = -0.1 * (v + 1)
        extrinsics[v, 2, 3] = 0.02 * v
        extrinsics[v, 3, 3] = 1.0
    return intrinsics, extrinsics


def make_sample_inputs(
    h: int, w: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Representative sample inputs for tracing."""
    yy, xx = np.mgrid[0:h, 0:w]
    views = []
    for v in range(NUM_VIEWS):
        base = (
            np.sin(xx / (16.0 + v)) * 0.3
            + np.cos(yy / (24.0 + v)) * 0.3
            + np.sin((xx + yy) / (40.0 + v)) * 0.2
        )
        views.append(np.clip(base + 0.5, 0.0, 1.0))
    image = np.stack(views).astype(np.float32)  # [V, H, W]
    image = np.repeat(image[:, None], 3, axis=1)  # [V, 3, H, W]
    intrinsics, extrinsics = make_camera_pose()
    return (
        torch.from_numpy(image),
        torch.from_numpy(np.repeat(intrinsics[None], NUM_VIEWS, axis=0)),
        torch.from_numpy(extrinsics),
    )


def normalize_neighbor_gathers(path: Path) -> int:
    """Replace the 60 axis-1 neighbor GatherElements with a 1-D Gather.

    Each index is an Expand of a (1, 2) base followed by ones. Reshape that base
    to a vector and Gather on axis 1, then drop the Expand. The quant frontend
    only fuses GatherElements whose index tail is (1, 1) and otherwise falls
    back to a reshape hardcoded for 2 views, so none may remain. The geometry
    MatMul expansion is not touched. Exact: the rewrite does not change values.
    """
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    model = onnx.load(str(path))
    inferred = shape_inference.infer_shapes(model)
    shapes = {
        v.name: [
            d.dim_value if d.HasField("dim_value") else None
            for d in v.type.tensor_type.shape.dim
        ]
        for v in (*inferred.graph.input, *inferred.graph.value_info)
    }
    producers = {v: n for n in model.graph.node for v in n.output}
    shape = "neighbor_gather_flat_shape"
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([-1], np.int64), shape)
    )
    nodes, replaced, dropped = [], [], set()
    for node in model.graph.node:
        expand = producers.get(node.input[1]) if node.op_type == "GatherElements" else None
        axis = next((a.i for a in node.attribute if a.name == "axis"), 0) if expand else None
        base = expand.input[0] if expand is not None and expand.op_type == "Expand" else None
        base_shape = shapes.get(base) if base else None
        data_shape = shapes.get(node.input[0]) if expand else None
        if (
            base is None
            or axis != 1
            or not base_shape
            or base_shape[:2] != [1, 2]
            or any(d != 1 for d in base_shape[2:])
            or not data_shape
            or data_shape[1] != NUM_VIEWS
        ):
            nodes.append(node)
            continue
        flat = node.name + "_flat_index"
        nodes.append(helper.make_node("Reshape", [base, shape], [flat], name=flat))
        nodes.append(
            helper.make_node(
                "Gather",
                [node.input[0], flat],
                list(node.output),
                name=node.name + "_axis1",
                axis=1,
            )
        )
        dropped.add(id(expand))
        replaced.append(node.name)
    nodes = [n for n in nodes if id(n) not in dropped]
    if len(replaced) != 60:
        raise RuntimeError(f"expected 60 neighbor gathers, rewrote {len(replaced)}")
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, str(path))
    return len(replaced)


def main() -> int:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    precache_dinov2(VIT_TYPE)
    disable_gradient_checkpointing()
    # Exporter-compat patches only. install_flat_rotate_sh and
    # DEPTHSPLAT_FLAT_COV rewrite the covariance math (they broadcast one
    # pixel's rotation across the whole camera) and are not applied.
    install_traceable_neighbors()
    install_elementwise_covariance()
    install_real_wigner_d()
    install_real_inverse()
    install_safe_atan2()
    install_broadcast_free_rotate_sh()
    encoder = build_encoder(VIT_TYPE)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    encoder_state = {
        key[len("encoder.") :]: value
        for key, value in state_dict.items()
        if key.startswith("encoder.")
    }
    encoder.load_state_dict(encoder_state, strict=True)
    encoder = encoder.eval().to(device)
    print(f"Loaded encoder weights from {args.ckpt}", flush=True)

    model = DepthSplatExport(encoder, NEAR, FAR).eval().to(device)
    h, w = IMAGE_HW
    image, intrinsics, extrinsics = make_sample_inputs(h, w)
    image = image.to(device)
    intrinsics = intrinsics.to(device)
    extrinsics = extrinsics.to(device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (image, intrinsics, extrinsics),
            str(args.output),
            opset_version=17,
            input_names=["image", "intrinsics", "extrinsics"],
            output_names=["means", "opac_out", "covariances", "harmonics"],
            do_constant_folding=True,
            dynamic_axes=None,
        )
    print(f"Exported ONNX: {args.output}", flush=True)

    postprocess_onnx(args.output)
    expanded = expand_geometry_matmuls(args.output)
    print(f"Expanded {expanded} geometry MatMuls into Slice + Mul + Add", flush=True)
    rewritten = normalize_neighbor_gathers(args.output)
    print(f"Rewrote {rewritten} neighbor GatherElements into 1-D Gather", flush=True)

    import onnx

    onnx_model = onnx.load(str(args.output))
    onnx.checker.check_model(onnx_model)
    print("ONNX checker passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
