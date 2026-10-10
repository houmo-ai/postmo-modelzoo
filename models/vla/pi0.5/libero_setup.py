#!/usr/bin/env python3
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

"""Configure LIBERO to use packaged local resources without network access."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path

import yaml

REQUIRED_ASSET_DIRS = (
    "articulated_objects",
    "stable_scanned_objects",
    "turbosquid_objects",
    "stable_hope_objects",
    "scenes",
)


def _libero_benchmark_root() -> Path:
    """Locate hf-libero's bundled BDDL and initial-state resources safely.

    Importing ``libero.libero`` before its config exists opens an interactive
    prompt. Finding the outer package first lets us write that config without
    triggering the prompt, which is essential in non-interactive CI jobs.
    """
    package = importlib.util.find_spec("libero")
    locations = package.submodule_search_locations if package is not None else None
    if not locations:
        raise RuntimeError("hf-libero is not installed")
    benchmark_root = Path(next(iter(locations))) / "libero"
    for name in ("bddl_files", "init_files"):
        if not (benchmark_root / name).is_dir():
            raise RuntimeError(
                f"incomplete hf-libero installation; missing {benchmark_root / name}"
            )
    return benchmark_root.resolve()


def configure_libero(assets_dir: Path, cache_root: Path) -> Path:
    """Select offline assets and create LIBERO's non-interactive path config.

    ``hf-libero`` otherwise downloads ``lerobot/libero-assets`` from Hugging
    Face on first use. The release downloader places the same resources beside
    the HMM files, so the demo must fail early when that offline payload is
    absent instead of silently accessing the network.
    """
    assets_dir = assets_dir.expanduser().resolve()
    missing = [name for name in REQUIRED_ASSET_DIRS if not (assets_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"incomplete offline LIBERO assets at {assets_dir}; missing: {missing}. "
            "Run get_model.py --type hmm --with-libero-assets to download "
            "the simulation resources."
        )

    benchmark_root = _libero_benchmark_root()
    config_root = cache_root.expanduser().resolve() / "libero"
    config_root.mkdir(parents=True, exist_ok=True)
    config_file = config_root / "config.yaml"
    config = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        # Policy evaluation does not read demonstrations, but LIBERO requires
        # the key to exist in its path configuration.
        "datasets": str(assets_dir.parent / "libero_datasets"),
        "assets": str(assets_dir),
    }
    with config_file.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_root)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    # hf-libero 0.1.x does not consult config["assets"] in get_assets_path().
    # Seed its process-local cache before LeRobot constructs any environments;
    # this prevents the fallback Hugging Face snapshot_download call.
    libero_package = importlib.import_module("libero.libero")
    libero_package._assets_path_cache = str(assets_dir)
    return assets_dir
