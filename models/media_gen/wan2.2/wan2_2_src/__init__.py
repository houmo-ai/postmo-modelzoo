# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Copyright 2026 HOUMO AI (modifications)
# Licensed under the Apache License, Version 2.0.
# See licenses/wan2.2/LICENSE.
# Source: https://github.com/Wan-Video/Wan2.2

"""Minimal Wan2.2 runtime used by the Merak T2V/I2V adapter.

Only the A14B T2V/I2V implementation required by quantization and HMONNX
runtime integration is vendored here.  S2V, Animate and TI2V are intentionally
outside this package.
"""

__all__ = ["WanI2V", "WanT2V"]


def __getattr__(name):
    if name == "WanI2V":
        from .image2video import WanI2V

        return WanI2V
    if name == "WanT2V":
        from .text2video import WanT2V

        return WanT2V
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
