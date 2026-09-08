# Copyright 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

import torch.distributed as dist


def get_world_size() -> int:
    """Return the active process-group size, or one for the PTQ/demo path."""

    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()
