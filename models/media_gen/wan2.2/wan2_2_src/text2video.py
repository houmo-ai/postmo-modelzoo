# Copyright 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

class WanT2V:
    """Compatibility marker for the removed upstream float T2V pipeline."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "The full WanT2V float pipeline is not bundled. "
            "Use ptq.py's resolved float loader or demo.py's HMM pipeline."
        )
