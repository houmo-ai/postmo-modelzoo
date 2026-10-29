# Copyright (c) 2026 HOUMO AI
#
# File: __init__.py
# Description:
#   Engine adapter factory for the `postmo` local backend.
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
"""Engine adapter factory for the `postmo` local backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from postmo_bench.engines.base import EngineAdapter

_VARIANTS = ("standard", "mtp", "dflash")


def create_adapter(variant: str, args: Any) -> EngineAdapter:
    """Build the adapter for --engine-variant. Heavy imports are deferred to
    the adapter constructors."""
    if variant == "standard":
        from postmo_bench.engines.qwen35 import Qwen35Adapter

        sampling_params = getattr(args, "postmo_sampling_params", None)
        return Qwen35Adapter(
            args.model_dir,
            model_name=args.model_name,
            model_size=args.model_size,
            ndevice=args.ndevice or 1,
            device_id=getattr(args, "device_id", 0),
            sampling_params=sampling_params,
            prefill_path=args.prefill_path,
            decode_path=args.decode_path,
            tokenizer_path=args.tokenizer_dir,
            embedding_path=args.embedding_path,
        )
    if variant == "mtp":
        from postmo_bench.engines.qwen35_mtp import Qwen35MtpAdapter

        return Qwen35MtpAdapter(
            args.model_dir,
            model_name=args.model_name,
            model_size=args.model_size,
            ndevice=args.ndevice or 1,
            device_id=getattr(args, "device_id", 0),
            prefill_path=args.prefill_path,
            prefill_mtp_path=args.prefill_mtp_path,
            decode_mtp_path=args.decode_mtp_path,
            decode_verify_path=args.decode_verify_path,
            embedding_path=args.embedding_path,
            tokenizer_path=args.tokenizer_dir,
        )
    if variant == "dflash":
        from postmo_bench.engines.qwen35_dflash import Qwen35DflashAdapter

        return Qwen35DflashAdapter(
            args.model_dir,
            model_name=args.model_name,
            model_size=args.model_size,
            ndevice=args.ndevice,
            device_id=getattr(args, "device_id", 0),
            num_draft_tokens=args.num_draft_tokens,
            verify_length=args.verify_length,
            embedding_path=args.embedding_path,
            tokenizer_path=args.tokenizer_dir,
            prefill_path=args.prefill_path,
            decode_path=args.decode_path,
        )
    raise ValueError(
        f"unknown engine variant {variant!r}; expected one of {_VARIANTS}"
    )


def infer_variant(model_dir: str | Path) -> str:
    """Best-effort variant detection from extracted artifact layout."""
    names = {p.name for p in Path(model_dir).rglob("*.hm*")}
    if any("dflash" in n or "draft_context" in n for n in names):
        return "dflash"
    if any("mtp" in n for n in names):
        return "mtp"
    return "standard"
