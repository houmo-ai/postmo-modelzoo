#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: common.py
# Description:
#   Provide common parsing utilities for PostMo model resources.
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

"""Small utilities owned by the standalone PostMo download package."""

import os
import shutil
import sys
import time
from typing import Union

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional for library users
    tqdm = None


class _LogProgress:
    """Write periodic progress to stderr when a terminal bar is unavailable."""

    def __init__(self, total: int, description: str, initial: int) -> None:
        self.total = total
        self.description = description
        self.initial = initial
        self.done = initial
        self.started = self.last_log = time.monotonic()
        self._write(self.started)

    def update(self, count: int) -> None:
        self.done += count
        now = time.monotonic()
        if now - self.last_log >= 15 or (
            self.done == self.total and self.done != self.last_logged_bytes
        ):
            self._write(now)

    def close(self) -> None:
        if self.done != self.last_logged_bytes:
            self._write(time.monotonic())

    def _write(self, now: float) -> None:
        percent = 100 * self.done / self.total if self.total else 100
        rate = (self.done - self.initial) / max(now - self.started, 0.001)
        mib = 1024 * 1024
        print(
            f"{self.description}: {percent:.1f}% "
            f"({self.done / mib:.1f}/{self.total / mib:.1f} MiB, "
            f"{rate / mib:.1f} MiB/s)",
            file=sys.stderr,
            flush=True,
        )
        self.last_log = now
        self.last_logged_bytes = self.done


def transfer_progress(total: int, description: str, initial: int = 0):
    """Return a compact terminal bar or a line-oriented progress logger."""
    if tqdm is not None and sys.stderr.isatty():
        try:
            columns = os.get_terminal_size(sys.stderr.fileno()).columns
        except (OSError, ValueError):
            columns = shutil.get_terminal_size().columns
        if columns >= 26:
            width = min(72, columns - 1)
            max_desc = min(28, width - (31 if width >= 52 else 18))
            if len(description) > max_desc:
                description = description[:max_desc - 3] + "..."
            return tqdm(
                total=total,
                initial=initial,
                desc=description,
                file=sys.stderr,
                ncols=width,
                bar_format="{desc} {percentage:3.0f}%|{bar:10}| {rate_fmt}"
                if width >= 52 else "{desc} {percentage:3.0f}%|{bar:6}|",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            )
    return _LogProgress(total, description, initial)


def parse_context_length(context_length: Union[int, str]) -> int:
    """Parse context lengths such as ``4096``, ``256k`` or ``0.5k``."""
    if isinstance(context_length, int):
        return context_length
    if isinstance(context_length, str):
        value = context_length.strip().lower()
        if value.endswith("k"):
            return int(float(value[:-1]) * 1024)
        if value.endswith("m"):
            return int(float(value[:-1]) * 1024 * 1024)
        return int(value)
    raise ValueError(f"unsupported context length value: {context_length}")
