# Copyright 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0
"""Render DepthSplat Gaussian outputs with the CUDA rasterizer.

Camera and scaling conventions are adapted from DepthSplat; see
DEPTHSPLAT_LICENSE.txt for its MIT license and copyright notice.
"""

from math import isqrt

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def render_cuda(
    extrinsics,
    intrinsics,
    near,
    far,
    image_shape,
    background_color,
    gaussian_means,
    gaussian_covariances,
    gaussian_sh_coefficients,
    gaussian_opacities,
):
    scale = 1 / near
    extrinsics = extrinsics.clone()
    extrinsics[:, :3, 3] *= scale[:, None]
    gaussian_means = gaussian_means * scale[:, None, None]
    gaussian_covariances = gaussian_covariances * scale[:, None, None, None] ** 2
    near, far = near * scale, far * scale

    inverse_k = intrinsics.inverse()
    vectors = torch.tensor(
        [[0, 0.5, 1], [1, 0.5, 1], [0.5, 0, 1], [0.5, 1, 1]],
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    rays = inverse_k @ vectors.T
    rays = rays / rays.norm(dim=1, keepdim=True)
    fov_x = (rays[:, :, 0] * rays[:, :, 1]).sum(dim=1).acos()
    fov_y = (rays[:, :, 2] * rays[:, :, 3]).sum(dim=1).acos()
    tan_x, tan_y = (fov_x / 2).tan(), (fov_y / 2).tan()

    projection = torch.zeros((len(near), 4, 4), dtype=torch.float32, device=near.device)
    projection[:, 0, 0] = 1 / tan_x
    projection[:, 1, 1] = 1 / tan_y
    projection[:, 3, 2] = 1
    projection[:, 2, 2] = far / (far - near)
    projection[:, 2, 3] = -(far * near) / (far - near)
    view = extrinsics.inverse().transpose(1, 2)
    full_projection = view @ projection.transpose(1, 2)
    sh = gaussian_sh_coefficients.transpose(-1, -2).contiguous()
    degree = isqrt(sh.shape[-2]) - 1
    row, col = torch.triu_indices(3, 3)

    images = []
    for i in range(len(near)):
        settings = GaussianRasterizationSettings(
            image_height=image_shape[0], image_width=image_shape[1],
            tanfovx=tan_x[i].item(), tanfovy=tan_y[i].item(),
            bg=background_color[i], scale_modifier=1.0,
            viewmatrix=view[i], projmatrix=full_projection[i],
            sh_degree=degree, campos=extrinsics[i, :3, 3],
            prefiltered=False, debug=False,
        )
        image, _ = GaussianRasterizer(settings)(
            means3D=gaussian_means[i],
            means2D=torch.zeros_like(gaussian_means[i]),
            shs=sh[i], colors_precomp=None,
            opacities=gaussian_opacities[i, ..., None],
            cov3D_precomp=gaussian_covariances[i, :, row, col],
        )
        images.append(image)
    return torch.stack(images)
