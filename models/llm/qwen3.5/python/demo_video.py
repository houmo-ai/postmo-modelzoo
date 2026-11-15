#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo_video.py
# Description:
#   Run Qwen3.6 video inference through the model-local PostMo Engine.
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

"""Run video and text prompts through Qwen3.5 Vision HMMs.

Videos use the Qwen video processor, native video tokens and temporal patches.
"""
import argparse
import os
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
IMODELZOO_ROOT = MODEL_DIR.parents[2]
HOUMO_EXAMPLES_PATH = Path(os.environ.get("HOUMO_EXAMPLES_PATH", str(IMODELZOO_ROOT)))
sys.path.insert(0, str(IMODELZOO_ROOT / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))

DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
DEFAULT_VIDEO_PATH = str(HOUMO_EXAMPLES_PATH / "data" / "video" / "beach.mp4")

from demo import HmQwen35, _parse_bool, _resolve_args


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)

    def reject_video_checkpoint(value):
        raise argparse.ArgumentTypeError(
            '--checkpoint-preprocess-dir is not supported for video requests'
        )
    parser.add_argument(
        '--video', default=DEFAULT_VIDEO_PATH,
        help='local video file or sorted RGB frame directory (default: data/video/beach.mp4)',
    )
    parser.add_argument(
        "--config", dest="config_path", type=str, default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml"
    )
    parser.add_argument("--model_name", dest="model_name", type=str, default=None, help="model name")
    parser.add_argument("--model_size", dest="model_size", type=str, default=None, help="model size")
    parser.add_argument(
        "--backend",
        choices=("hmm", "hmonnx"),
        default="hmm",
        help="runtime backend (default: hmm)",
    )
    parser.add_argument("--question", dest="question", type=str, default="描述这段视频。", help="question or instruction")
    parser.add_argument("--system_prompt", dest="system_prompt", type=str, default=None, help="system prompt")
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="enable thinking mode",
    )
    parser.add_argument("--prefill_path", dest="prefill_path", type=str, default=None, help="prefill HMM path")
    parser.add_argument("--decode_path", dest="decode_path", type=str, default=None, help="decode HMM path")
    parser.add_argument("--embedding_path", dest="embedding_path", type=str, default=None, help="embedding path")
    parser.add_argument(
        "--vision_path", dest="vision_path", nargs="+", action="append", default=None, help="vision HMM paths"
    )
    parser.add_argument("--tokenizer_dir", dest="tokenizer_dir", type=str, default=None, help="tokenizer directory")
    parser.set_defaults(image_path=None)
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, help="number of devices")
    parser.add_argument("--batch", dest="batch", type=int, default=1, help="inference batch size")
    parser.add_argument(
        "--vision_min_pixels", dest="vision_min_pixels", type=int, default=65536, help="minimum image pixels"
    )
    parser.add_argument(
        "--num_position_embeddings",
        dest="num_position_embeddings",
        type=int,
        default=2304,
        help="visual position embeddings",
    )
    parser.add_argument(
        "--visual_rope_cache_length",
        dest="visual_rope_cache_length",
        type=int,
        default=3072,
        help="visual RoPE cache length",
    )
    parser.add_argument("--patch_size", dest="patch_size", type=int, default=16, help="vision patch size")
    parser.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        help="maximum generated tokens; omit to generate until EOS or context capacity",
    )
    parser.add_argument(
        "--do-argmax",
        dest="do_argmax",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="use deterministic argmax instead of sampling",
    )
    parser.add_argument("--seed", dest="seed", type=int, default=42, help="random sampling seed")
    parser.add_argument("--temperature", dest="temperature", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=20, help="top-k filtering")
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=0.95, help="top-p filtering")
    parser.add_argument("--presence-penalty", dest="presence_penalty", type=float, default=0.0, help="presence penalty")
    parser.add_argument(
        "--repetition-penalty", dest="repetition_penalty", type=float, default=1.0, help="repetition penalty"
    )
    parser.add_argument("--lora", dest="lora", action="store_true", default=False, help="enable LoRA")
    parser.add_argument(
        "--perf",
        dest="perf",
        type=_parse_bool,
        default=True,
        nargs="?",
        const=True,
        help="enable performance reporting",
    )
    parser.add_argument(
        "--it", dest="it", type=_parse_bool, default=False, nargs="?", const=True, help="interactive mode"
    )
    parser.add_argument(
        "--history",
        dest="history",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="retain history in interactive mode",
    )
    parser.add_argument(
        "--checkpoint-preprocess-dir",
        dest="checkpoint_preprocess_dir",
        type=reject_video_checkpoint,
        default=None,
        help="unsupported for video requests",
    )
    parser.add_argument(
        "--token-argmax-single",
        dest="token_argmax_single",
        type=str,
        default=None,
        help="standalone token-argmax HMM for decode logits [1,1,V]; default off",
    )
    return parser


def main():
    parser = get_args()
    args = parser.parse_args()
    if args.it or args.history:
        parser.error('video demo supports one request without history')
    video = Path(args.video).expanduser().resolve()
    if not video.is_file() and not video.is_dir():
        raise FileNotFoundError(video)
    # Nonempty media list enables the existing Engine vision preflight.
    images = [str(video)]
    content = [
        {"type": "video", "video": str(video)},
        {"type": "text", "text": args.question},
    ]
    args = _resolve_args(args)
    model = HmQwen35(args=args)
    print(f'Q: {args.question}\nA: ', end='', flush=True)
    for chunk in model.generate(
        args.question, images=images, user_content=content,
        max_new_tokens=args.max_new_tokens, keep_history=False,
        system_prompt=args.system_prompt, enable_thinking=args.enable_thinking,
    ):
        print(chunk, end='', flush=True)
    print()
    if args.perf:
        model.print_perf()


if __name__ == '__main__':
    main()
