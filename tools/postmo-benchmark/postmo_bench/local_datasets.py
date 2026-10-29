# Copyright (c) 2026 HOUMO AI
#
# File: local_datasets.py
# Description:
#   Local dataset loading for HF arrow caches and parquet repo clones. The
#   vendored datasets.py calls the module-global ``load_dataset`` symbol.
#   The CLI installs :func:`local_load_dataset` in its place so
#   ``--dataset-path`` can point at local directories in the formats the
#   user copied: - HF datasets cache dirs containing ``*.arrow`` files (e.g.
#   ``datasets/openai___gsm8k/main/0.0.0/<hash>/gsm8k-test.arrow``) - HF hub
#   repo clones containing ``*.parquet`` (e.g. ``datasets/wikitext``)
#   Anything else falls through to the real ``datasets.load_dataset``.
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
"""Local dataset loading for HF arrow caches and parquet repo clones.

The vendored datasets.py calls the module-global ``load_dataset`` symbol. The
CLI installs :func:`local_load_dataset` in its place so ``--dataset-path`` can
point at local directories in the formats the user copied:

- HF datasets cache dirs containing ``*.arrow`` files
  (e.g. ``datasets/openai___gsm8k/main/0.0.0/<hash>/gsm8k-test.arrow``)
- HF hub repo clones containing ``*.parquet`` (e.g. ``datasets/wikitext``)

Anything else falls through to the real ``datasets.load_dataset``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _by_subset(files: list[Path], subset: str | None) -> list[Path]:
    """Narrow candidates to those under a dir/file matching the subset name
    (HF cache layout puts the subset in the parent dirs)."""
    if not subset:
        return files
    subset_lower = subset.lower()
    matched = [p for p in files if subset_lower in str(p).lower()]
    return matched or files


def _find_arrow(path: Path, subset: str | None, split: str) -> Path | None:
    arrows = _by_subset(sorted(path.rglob("*.arrow")), subset)
    if not arrows:
        return None
    split_lower = (split or "").lower()
    for candidate in arrows:
        if split_lower and split_lower in candidate.stem.lower():
            return candidate
    return arrows[0]


def _find_parquet(path: Path, subset: str | None, split: str) -> list[str] | None:
    parquets = _by_subset(sorted(path.rglob("*.parquet")), subset)
    if not parquets:
        return None
    split_lower = (split or "").lower()
    matched = [
        str(p) for p in parquets if split_lower and split_lower in p.stem.lower()
    ]
    return matched or [str(p) for p in parquets]


def local_load_dataset(
    path: str,
    name: str | None = None,
    split: str | None = None,
    streaming: bool = False,
    trust_remote_code: bool = False,
    **kwargs: Any,
) -> Any:
    """Drop-in replacement for datasets.load_dataset with local-dir support."""
    local = Path(path) if isinstance(path, str) else None
    if local is not None and local.is_dir():
        import datasets as hf_datasets

        arrow = _find_arrow(local, name, split or "")
        if arrow is not None:
            logger.info("loading local arrow dataset: %s", arrow)
            dataset = hf_datasets.Dataset.from_file(str(arrow))
            if streaming:
                dataset = dataset.to_iterable_dataset()
            return dataset

        parquet_files = _find_parquet(local, name, split or "")
        if parquet_files is not None:
            logger.info("loading local parquet dataset: %s", parquet_files)
            if len(parquet_files) == 1:
                return hf_datasets.Dataset.from_parquet(parquet_files[0])
            return hf_datasets.load_dataset(
                "parquet", data_files=parquet_files, split="train"
            )

        raise ValueError(
            f"local dataset dir {local} contains no .arrow or .parquet files"
        )

    from datasets import load_dataset as real_load_dataset

    return real_load_dataset(
        path,
        name=name,
        split=split,
        streaming=streaming,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
