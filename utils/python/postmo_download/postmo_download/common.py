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

from typing import Union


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
