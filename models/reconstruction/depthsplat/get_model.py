# Copyright 2026 HOUMO AI
#
# File: get_model.py
# Description:
#   Download DepthSplat model for 3D scene reconstruction
#   (feed-forward Gaussian Splatting).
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
import sys
import argparse
from pathlib import Path
from hmatc.utils.utils import get_file_from_jfrog, get_houmo_version

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

# 校准与评测分开打包，两种视角共用，解压后目录与本示例一致。
CALIB_PATH = "models/dataset/depthsplat_calib.tar.xz"
TEST_PATH = "models/dataset/depthsplat_test.tar.xz"

# 浮点 ONNX 与编译包都按视角区分，batch 是视角数。
VARIANTS = {
    "2v": {"raw": "models/raw/onnx/depthsplat_2v_256x256.onnx", "batch": 2},
    "6v": {"raw": "models/raw/onnx/depthsplat_6v_512x960.onnx", "batch": 6},
}


def get_args() -> argparse.Namespace:
    """Parse commandline."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type",
        dest="model_type",
        type=str,
        default="hmm",
        choices=["raw", "hmm"],
        help="which model type to get, choise in [raw, hmm]",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="2v",
        choices=sorted(VARIANTS),
        help="2v is 256x256, 6v is 512x960",
    )
    parser.add_argument(
        "--build_model_dir",
        dest="build_model_dir",
        type=str,
        default="",
        help="where to save the compiled model, default output_<variant>/<target>",
    )
    parser.add_argument(
        "--data_dir", "--data-dir",
        type=str,
        default=".",
        help="directory for downloaded and extracted datasets",
    )
    parser.add_argument(
        "--model_dir",
        dest="model_dir",
        type=str,
        default="",
        help="where to save downloaded model",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    model_type = args.model_type
    model_dir = args.model_dir
    variant = VARIANTS[args.variant]

    model_name = "depthsplat"
    ncore = 2
    opt_level = "O2"
    version = get_houmo_version()
    target = HOUMO_TARGET
    batch = variant["batch"]
    build_model_dir = args.build_model_dir or os.path.join(
        f"output_{args.variant}", target
    )
    build_path = (
        f"models/{target.lower()}-{version}/{model_name}/"
        f"{model_name}_{args.variant}_{target}_b{batch}_{ncore}core_{opt_level}_{version}.tar.xz"
    )

    # 校准与评测数据分开下载，解压到本目录得到 calib/ 和 data/。
    for archive in (CALIB_PATH, TEST_PATH):
        if not get_file_from_jfrog(archive, args.data_dir, args.data_dir):
            sys.exit(1)

    if model_type == "raw":
        # Save beside the example so the test flow can publish the workspace
        # root; the model cache directory is outside the workspace.
        if not get_file_from_jfrog(variant["raw"], model_dir or "."):
            sys.exit(1)

    if model_type == "hmm":
        if not get_file_from_jfrog(build_path, model_dir, build_model_dir):
            sys.exit(1)
