# Copyright (c) 2026 HOUMO AI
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

"""Model-independent Prompt and Tokenizer checkpoint data."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PreprocessCheckpoint:
    """Data produced after Chat Template and Tokenizer processing."""

    request_id: str
    raw_prompt: str
    rendered_prompt: str
    messages: tuple[dict[str, Any], ...]
    input_ids: Any
    attention_mask: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if Path(self.request_id).name != self.request_id or self.request_id in {".", ".."}:
            raise ValueError("request_id must be a single path component")
        if not isinstance(self.raw_prompt, str) or not self.raw_prompt:
            raise ValueError("raw_prompt must be a non-empty string")
        if not isinstance(self.rendered_prompt, str) or not self.rendered_prompt:
            raise ValueError("rendered_prompt must be a non-empty string")
        if not isinstance(self.messages, tuple):
            raise TypeError("messages must be a tuple")
