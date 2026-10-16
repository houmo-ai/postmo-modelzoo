# Copyright 2025 HOUMO AI
#
# SPDX-License-Identifier: Apache-2.0

import os
from hmatc.utils.utils import hmatc_get_file

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"
HMM_VERSION = "v1.2.0"
HMEVAL_MODEL_PATH = "models/tools/hmeval"

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download Qwen3-VL-8B hmm model")
    parser.add_argument("--download-dir", default="./models", help="Download directory")
    parser.add_argument("--model-size", default="4b", help="Model size")
    parser.add_argument("--context-length", default="32k", help="Context length")
    args = parser.parse_args()

    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": HMM_VERSION,
        "model_type": "llm",
        "model_name": "qwen3-vl",
        "model_info": {
            "model_size": args.model_size,
            "ncore": 2,
            "ndevice": 1,
            "context_len": args.context_length,
            "prefill_len": 256,
            "batch": 1,
        },
        "hmm_files": {
            "hmm_path": (
                f"{HMEVAL_MODEL_PATH}/qwen3-vl/"
                f"hmm_xh2_qwen3-vl_{args.model_size}_256_{args.context_length}_"
                f"b1_1chip_2cores_{HMM_VERSION}.zip"
            ),
        },
        "modelscope_repo": {
            "repo_ids": [f"Qwen/Qwen3-VL-{args.model_size.upper()}-Instruct"],
            "local_dirs": [f"{args.download_dir}/tokenizers"],
        },
    }

    _, ret_dict = hmatc_get_file(
        model_cfgs,
        file_type="hmm",
        download_dir=args.download_dir,
        extract_dir=None,
        source_type="jfrog",
        extract_to_archive_name=True,
    )
    if not ret_dict.get("ret", False):
        exit(1)
