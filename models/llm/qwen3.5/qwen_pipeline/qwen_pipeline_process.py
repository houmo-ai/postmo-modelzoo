# Copyright (c) 2026 HOUMO AI
#
# File: qwen_pipeline_process.py
# Description:
#   Qwen3.8 Pipeline CPU-side text, vision, and token processing.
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

"""Qwen3.8 Pipeline CPU processing, including Qwen3.5-compatible vision input."""

from __future__ import annotations

import sys
from pathlib import Path


# Reuse the already validated Qwen3.5 tokenizer, chat-template, vision and
# incremental decoding semantics without adding code to the shared engine.
MODEL_FAMILY_DIR = Path(__file__).resolve().parent.parent
if str(MODEL_FAMILY_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_FAMILY_DIR))

from qwen_process import Qwen35PreparedRequest, Qwen35Process


QwenPipelineRequest = Qwen35PreparedRequest


class QwenPipelineProcess(Qwen35Process):
    """Use Qwen3.5-compatible text/vision preprocessing for the pipeline graph."""
