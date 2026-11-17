# Copyright (c) 2026 HOUMO AI
#
# File: launch.py
# Description:
#   Resolve the compiled-model directory from HMATC configs.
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
#
# Sol-H3 licensing:
# This file's Apache-2.0 license covers the HOUMO integration code only.
# Model weights and separately downloaded author sources retain their own terms.
# See models/media_gen/minimax-h3/README.MD, repository-root NOTICE and
# THIRD_PARTY_NOTICES, under "MiniMax Sol-H3", for sources and conditions.

"""Locate compiled models for the demo; host resources live in hmquant/."""

import os
from pathlib import Path

import yaml


def config_hmm_directory(path):
    config = yaml.safe_load(Path(path).expanduser().read_text())
    if not isinstance(config, dict) or config.get("version") != 2:
        raise ValueError("Demo requires an HMATC version-2 YAML configuration")
    model = config.get("model")
    if not isinstance(model, dict) or model.get("model_id") != "sol-h3":
        raise ValueError("Demo config must select model.model_id=sol-h3")
    target = config.get("target") or os.environ.get("HOUMO_TARGET", "xh2")
    if target != "xh2":
        raise ValueError("Sol-H3 HMM demo requires target=xh2")
    save_dir = config.get("save_dir") or "./output"
    return (Path(save_dir).expanduser() / target).resolve()
