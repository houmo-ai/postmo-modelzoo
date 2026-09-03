# Copyright (c) 2026 HOUMO AI
#
# File: common.py
# Description:
#     This file contains common functions used by other scripts.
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

import os
import yaml
from pathlib import Path
from loguru import logger


def get_platform():
    import platform

    return platform.machine()


def get_houmo_version():
    """Get the Houmo version from environment variable HOUMO_VERSION.

    Returns:
        str: The Houmo version string with 'v' prefix

    Raises:
        ValueError: If HOUMO_VERSION environment variable is not set or version format is invalid
    """
    import re

    v = os.getenv("HOUMO_VERSION")
    if v is None:
        raise ValueError("Please set HOUMO_VERSION env")

    def check_version(version_str):
        pattern = r"^(v)?(\d+)\.(\d+)\.(\d+)(\.dev\d{8})?$"
        return bool(re.match(pattern, version_str))

    if not check_version(v):
        raise ValueError(f"Invalid houmo version: {v}")

    return v if v.startswith("v") else f"v{v}"


def get_parallel_jobs():
    import multiprocessing

    return max(1, int(multiprocessing.cpu_count() * 0.7))


def get_model_configs(
    config_path: str,
    config_key: str = "model_configs",
):
    """Get model configs from config.yaml.

    Args:
        config_path (str): Path to config yaml.
        config_key (str): Config key to read, default is ``model_configs``.

    Returns:
        tuple:
            - ``(default_model_size, default_model_name, model_configs)``.
    """
    config = {}
    if not config_path or config_path is None or not os.path.exists(config_path):
        return "", {}

    with open(config_path, "r") as f:
        config = yaml.safe_load(f) or {}

    default_model_name = config.get("default_model_name", "")
    default_model_size = config.get("default_model_size", "")
    model_configs = config.get(config_key, {}) or {}

    return default_model_size, default_model_name, model_configs


def first_not_none(*values):
    """Return the first value that is not None."""
    for value in values:
        if value is not None:
            return value
    return None


def parse_context_length(context_length):
    """Parse context length values like 4096, 256k or 0.5k into an integer."""
    if isinstance(context_length, int):
        return context_length
    if isinstance(context_length, str):
        lower_value = context_length.strip().lower()
        if lower_value.endswith("k"):
            return int(float(lower_value[:-1]) * 1024)
        return int(lower_value)
    raise ValueError(f"Unsupported context length value: {context_length}")


def check_gpu() -> bool:
    """
    Check if the host has a GPU.
    """
    import subprocess

    try:
        result = subprocess.run(
            "nvidia-smi --query-gpu=count --format=csv,noheader,nounits | wc -l",
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
        if result.returncode == 0 and int(result.stdout.strip()) > 0:
            return True
        return False
    except Exception as e:
        logger.info(f"Not install GPU driver, error msg: {e}")
        return False


def find_configs_merak_dir() -> Path:
    """Find the directory containing the configs_merak directory."""
    import importlib.util

    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Python package xhmodel_merak not found")

    package_dir = Path(next(iter(spec.submodule_search_locations)))
    configs_dir = package_dir.parent / "configs_merak"
    if not configs_dir.is_dir():
        raise FileNotFoundError(f"configs_merak directory not found next to xhmodel_merak: {configs_dir}")
    return configs_dir


def find_hmonnx_file(model_dir: str, pattern: str = "hmquant_*.onnx", return_type: str = "single"):
    """Find ONNX files matching the specified pattern in the given directory."""
    import glob

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Directory not found: {model_dir}")

    matches = glob.glob(f"{model_dir}/{pattern}")
    if not matches:
        # Fallback: try without 'hmquant_' prefix
        fallback_pattern = pattern.replace("hmquant_", "")
        matches = glob.glob(f"{model_dir}/{fallback_pattern}")

    if return_type == "single" and matches:
        return matches[0]  # Return the first match if single file is expected
    return matches
