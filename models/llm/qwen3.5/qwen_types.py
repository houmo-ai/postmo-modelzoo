# Copyright (c) 2026 HOUMO AI
#
# File: qwen_types.py
# Description:
#   Qwen3.5 model-local request data types.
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

"""Qwen3.5 model-local request data."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Qwen35Request:
    request_id: str
    prompt: str
    max_new_tokens: int | None
    images: tuple[Any, ...] = ()
    keep_history: bool = False
    system_prompt: str | None = None
    user_content: tuple[Any, ...] | None = None
    enable_thinking: bool = False
    image_after: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.prompt, str) or not self.prompt:
            raise ValueError("prompt must be a non-empty string")
        if self.max_new_tokens is not None:
            if isinstance(self.max_new_tokens, bool) or self.max_new_tokens <= 0:
                raise ValueError("max_new_tokens must be greater than zero")
        if isinstance(self.keep_history, bool) is False:
            raise TypeError("keep_history must be a boolean")
        if self.user_content is not None and not isinstance(self.user_content, tuple):
            raise TypeError("user_content must be a tuple or None")
        if not isinstance(self.enable_thinking, bool):
            raise TypeError("enable_thinking must be a boolean")
        if not isinstance(self.image_after, bool):
            raise TypeError("image_after must be a boolean")
