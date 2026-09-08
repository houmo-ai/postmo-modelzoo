# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Copyright 2026 HOUMO AI (modifications)
# Licensed under the Apache License, Version 2.0.
# See licenses/wan2.2/LICENSE.
# Source: https://github.com/Wan-Video/Wan2.2

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from .wan_i2v_A14B import i2v_A14B
from .wan_t2v_A14B import t2v_A14B

WAN_CONFIGS = {
    "t2v-A14B": t2v_A14B,
    "i2v-A14B": i2v_A14B,
}

__all__ = ["WAN_CONFIGS"]
