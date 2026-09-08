# Copyright 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

class WanI2V:
    """Compatibility marker for the removed upstream float I2V pipeline."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "The full WanI2V float pipeline is not bundled. "
            "Use ptq.py's resolved float loader or demo.py's HMM pipeline."
        )
