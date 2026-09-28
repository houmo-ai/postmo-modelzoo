#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description: Demo script for running end-to-end inference with exported
# MOSS-Transcribe-Diarize HMM models via tcim_lite.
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

import argparse
import os
import re
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoProcessor, AutoTokenizer
from loguru import logger
import tcim_lite as tcim
from hmatc.python.get_hm_devices import get_hm_devices
from hmatc.utils.utils import first_not_none, get_model_configs

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(FILE_DIR, "config.yaml")
IMODELZOO_ROOT = os.path.abspath(os.path.join(FILE_DIR, "../../.."))
HOUMO_EXAMPLES_PATH = os.getenv("HOUMO_EXAMPLES_PATH", IMODELZOO_ROOT)
DEFAULT_AUDIO = os.path.join(HOUMO_EXAMPLES_PATH, "data", "audio", "audio.mp3")
SAMPLING_RATE = 16000
AUDIO_WINDOW_SECONDS = 30
AUDIO_WINDOW_SAMPLES = SAMPLING_RATE * AUDIO_WINDOW_SECONDS
WHISPER_ENCODER_STRIDE = 2
AUDIO_MERGE_SIZE = 4
DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)
AUDIO_PAD_TOKEN = "<|audio_pad|>"


def parse_argmax(value: str) -> bool:
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    raise argparse.ArgumentTypeError("this demo only supports Argmax decoding")


def get_default_processor_dir(model_config: dict) -> str:
    repo_ids = model_config.get("modelscope_repo", [])
    if repo_ids:
        return repo_ids[0].rsplit("/", maxsplit=1)[-1]
    model_name = model_config.get("model_name", "moss-transcribe-diarize")
    model_size = model_config.get("model_size", "0.9b")
    return f"{model_name}-{model_size}"


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MOSS-Transcribe-Diarize Tcim Inference Demo")
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="path to config.yaml",
    )
    parser.add_argument("--model_name", dest="model_name", type=str, default=None)
    parser.add_argument("--model_size", dest="model_size", type=str, default=None)
    parser.add_argument(
        "--processor_path",
        type=str,
        default=None,
        help="Processor/config path or Hub ID",
    )
    parser.add_argument("--encode_path", type=str, default=None)
    parser.add_argument("--prefill_path", type=str, default=None)
    parser.add_argument("--decode_path", type=str, default=None)
    parser.add_argument(
        "--embedding_path",
        type=str,
        default=os.path.join("output", HOUMO_TARGET, "hmquant", "quant_embedding.pt"),
        help="token embedding weight path",
    )
    parser.add_argument(
        "--lm_head_path",
        type=str,
        default=os.path.join("output", HOUMO_TARGET, "hmquant", "lm_head.pt"),
        help="host lm_head weight path",
    )
    parser.add_argument("--ndevice", type=int, default=None)
    parser.add_argument("--audio", type=str, default=DEFAULT_AUDIO)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument(
        "--do-argmax",
        nargs="?",
        const=True,
        default=True,
        type=parse_argmax,
        help="use deterministic Argmax decoding (default: true)",
    )
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    if args.processor_path is None:
        args.processor_path = get_default_processor_dir(model_config)

    model_prefix = f"{args.model_name}-{args.model_size}"
    if args.encode_path is None:
        args.encode_path = os.path.join(
            "output", HOUMO_TARGET, f"{model_prefix}_encode.hmm"
        )
    if args.prefill_path is None:
        args.prefill_path = os.path.join(
            "output", HOUMO_TARGET, f"{model_prefix}_prefill.hmm"
        )
    if args.decode_path is None:
        args.decode_path = os.path.join(
            "output", HOUMO_TARGET, f"{model_prefix}_decode.hmm"
        )
    if args.ndevice > 1:
        if args.prefill_path.endswith(".hmm"):
            args.prefill_path = args.prefill_path.replace(".hmm", ".hmms")
        if args.decode_path.endswith(".hmm"):
            args.decode_path = args.decode_path.replace(".hmm", ".hmms")
    return args


def _audio_token_length(num_samples: int, hop_length: int, merge_size: int) -> int:
    stride = int(hop_length) * WHISPER_ENCODER_STRIDE * int(merge_size)
    return (int(num_samples) - 1) // stride + 1


def _load_state_tensor(path: str) -> torch.Tensor:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        if "projection.weight" in state:
            return state["projection.weight"]
        if "weight" in state:
            return state["weight"]
        if "lm_head" in state:
            nested = state["lm_head"]
            if isinstance(nested, dict) and "weight" in nested:
                return nested["weight"]
            if hasattr(nested, "weight"):
                return nested.weight
        raise KeyError(f"unsupported weight dict keys in {path}: {list(state.keys())[:8]}")
    if hasattr(state, "weight"):
        return state.weight
    return state


class HmMossTranscribeDiarize:
    def __init__(self, args):
        self.ndevice = args.ndevice
        dev_manager = tcim.runtime.DevManager(
            get_hm_devices(self.ndevice), "Xh2HalBackend"
        )
        weight_manager = tcim.runtime.WeightManager(dev_manager)
        option1 = tcim.runtime.Option(weight_manager)
        option2 = tcim.runtime.Option(weight_manager)
        option3 = tcim.runtime.Option(weight_manager)

        logger.info(f"Loading encoder from: {args.encode_path}")
        self.encoder_sess = tcim.runtime.load(args.encode_path, option=option1)
        logger.info("encoder model loaded")

        logger.info(f"Loading prefill from: {args.prefill_path}")
        self.prefill_sess = tcim.runtime.load(args.prefill_path, option=option2)
        logger.info("prefill model loaded")

        self.num_hidden_layers = self._get_nblocks()
        dummy_tensor_names = [
            f"model_layers_{i}_self_attn_kcache_input"
            for i in range(self.num_hidden_layers)
        ]
        dummy_tensor_names += [
            f"model_layers_{i}_self_attn_vcache_input"
            for i in range(self.num_hidden_layers)
        ]
        option3.set_dummy_tensors(dummy_tensor_names)

        logger.info(f"Loading decode from: {args.decode_path}")
        self.decode_sess = tcim.runtime.load(args.decode_path, option=option3)
        logger.info("decode model loaded")

        self.embed_input_name = self._language_embed_name(self.prefill_sess)
        self.max_prefill = self.prefill_sess.get_input_info(self.embed_input_name).shape[1]
        self.hidden_size = self.prefill_sess.get_input_info(self.embed_input_name).shape[2]
        self.context_max_length = self.prefill_sess.get_input_info(
            dummy_tensor_names[0]
        ).shape[2]

        for name in dummy_tensor_names:
            cache = self.prefill_sess.get_input(name)
            self.decode_sess.set_input(name, cache)

        logger.info(f"Loading processor and tokenizer from: {args.processor_path}")
        self.processor = AutoProcessor.from_pretrained(
            args.processor_path, trust_remote_code=True
        )
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                args.processor_path, trust_remote_code=True
            )
        self.audio_token_id = int(
            getattr(self.processor, "audio_token_id", None)
            or self.tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
        )
        eos = self.tokenizer.eos_token_id
        self.eos_token_ids = [eos] if isinstance(eos, int) else list(eos or [])
        self.hop_length = int(getattr(self.processor.feature_extractor, "hop_length", 160))
        self.merge_size = int(getattr(self.processor, "audio_merge_size", AUDIO_MERGE_SIZE))
        self.n_samples = int(
            getattr(self.processor.feature_extractor, "n_samples", AUDIO_WINDOW_SAMPLES)
        )

        logger.info(f"Loading token embedding from: {args.embedding_path}")
        embed_w = _load_state_tensor(args.embedding_path).float()
        self.embed_tokens = nn.Embedding(*embed_w.shape).eval()
        self.embed_tokens.weight.data.copy_(embed_w)

        lm_path = args.lm_head_path
        if os.path.isfile(lm_path):
            logger.info(f"Loading lm_head from: {lm_path}")
            lm_w = _load_state_tensor(lm_path).float()
        else:
            logger.warning(f"{lm_path} not found, using tied embedding as lm_head")
            lm_w = embed_w
        self.lm_head = nn.Linear(lm_w.shape[1], lm_w.shape[0], bias=False).eval()
        self.lm_head.weight.data.copy_(lm_w)

        self.encoder_time = 0.0
        self.prefill_time = 0.0
        self.decode_time = 0.0
        self.ttft_time = 0.0
        self.e2e_time = 0.0

    def _get_nblocks(self) -> int:
        input_names = [
            self.prefill_sess.get_input_name(i)
            for i in range(self.prefill_sess.get_num_inputs())
        ]
        pattern = r"^model_layers_(\d+)_self_attn_kcache_input$"
        return sum(1 for item in input_names if re.match(pattern, item))

    @staticmethod
    def _language_embed_name(sess) -> str:
        names = [sess.get_input_name(i) for i in range(sess.get_num_inputs())]
        for name in ("input_embeds", "inputs_embeds", "input_1"):
            if name in names:
                return name
        raise RuntimeError(f"language graph missing embedding input, got {names[:8]}")

    def _load_audio(self, audio_input) -> np.ndarray:
        if isinstance(audio_input, np.ndarray):
            return np.asarray(audio_input, dtype=np.float32).reshape(-1)
        import torchaudio

        if not os.path.exists(audio_input):
            raise FileNotFoundError(f"Audio file {audio_input} does not exist.")
        waveform, orig_sr = torchaudio.load(audio_input)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)
        else:
            waveform = waveform.squeeze(0)
        if orig_sr != SAMPLING_RATE:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=orig_sr, new_freq=SAMPLING_RATE
            )
        return waveform.numpy().astype(np.float32)

    def _extract_features(self, chunk: np.ndarray) -> np.ndarray:
        padded = chunk
        if padded.shape[0] < self.n_samples:
            padded = np.pad(padded, (0, self.n_samples - padded.shape[0]))
        else:
            padded = padded[: self.n_samples]
        features = self.processor.feature_extractor(
            padded,
            sampling_rate=SAMPLING_RATE,
            padding="max_length",
            max_length=self.n_samples,
            truncation=True,
            return_tensors="np",
        )["input_features"][0]
        return np.asarray(features, dtype=np.float32)

    def _run_encoder(self, input_features: np.ndarray) -> np.ndarray:
        if input_features.ndim == 2:
            input_features = input_features[None, ...]
        encoder_input_name = self.encoder_sess.get_input_name(0)
        self.encoder_sess.set_input(
            encoder_input_name, input_features.astype(np.float16)
        )
        start_time = time.time()
        self.encoder_sess.run()
        self.encoder_sess.sync()
        self.encoder_time += time.time() - start_time
        output = self.encoder_sess.get_output(self.encoder_sess.get_output_name(0))
        return np.asarray(output.numpy())

    def _prompt_ids(self, prompt: Optional[str], num_audio_tokens: int) -> np.ndarray:
        instruction = (prompt or DEFAULT_PROMPT).strip() or DEFAULT_PROMPT
        apply = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply):
            text = apply(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio"},
                            {"type": "text", "text": instruction},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n<|audio_start|>{AUDIO_PAD_TOKEN}<|audio_end|>\n"
                f"{instruction}<|im_end|>\n<|im_start|>assistant\n"
            )
        expand = getattr(self.processor, "_expand_audio_token", None)
        if callable(expand):
            max_length = int(getattr(self.tokenizer, "model_max_length", 0) or 131072)
            ids = expand(text, int(num_audio_tokens), max_length)
            return np.asarray(ids, dtype=np.int64)
        raise RuntimeError("processor missing _expand_audio_token")

    def _project_hidden(self, hidden: np.ndarray) -> int:
        hidden_t = torch.from_numpy(np.asarray(hidden)).float()
        if hidden_t.ndim == 3:
            hidden_t = hidden_t[:, -1, :]
        elif hidden_t.ndim == 2:
            hidden_t = hidden_t[-1:]
        logits = self.lm_head(hidden_t)
        return int(
            torch.argmax(logits.to(dtype=torch.float64), dim=-1)
            .reshape(-1)[0]
            .item()
        )

    def _run_prefill(self, embeds: np.ndarray) -> Tuple[int, int]:
        seq_len = embeds.shape[0]
        last_id = None
        for offset in range(0, seq_len, self.max_prefill):
            block = embeds[offset : offset + self.max_prefill]
            valid = block.shape[0]
            padded = np.zeros((1, self.max_prefill, self.hidden_size), dtype=np.float16)
            padded[0, :valid] = block.astype(np.float16)
            self.prefill_sess.set_input(self.embed_input_name, padded)
            self.prefill_sess.set_input(
                "valid_length", np.array([offset], dtype=np.int32)
            )
            self.prefill_sess.set_input(
                "current_length", np.array([valid], dtype=np.int32)
            )
            start_time = time.time()
            self.prefill_sess.run()
            self.prefill_sess.sync()
            self.prefill_time += time.time() - start_time
            hidden = self.prefill_sess.get_output(
                self.prefill_sess.get_output_name(0)
            ).numpy()
            last_id = self._project_hidden(hidden)
        return last_id, seq_len

    def _run_decode(self, token_id: int, valid_length: int) -> int:
        token_tensor = torch.tensor([[token_id]])
        next_embed = self.embed_tokens(token_tensor).half().detach().numpy()
        self.decode_sess.set_input(
            self._language_embed_name(self.decode_sess), next_embed.astype(np.float16)
        )
        self.decode_sess.set_input(
            "valid_length", np.array([valid_length], dtype=np.int32)
        )
        self.decode_sess.set_input("current_length", np.array([1], dtype=np.int32))
        start_time = time.time()
        self.decode_sess.run()
        self.decode_sess.sync()
        self.decode_time += time.time() - start_time
        hidden = self.decode_sess.get_output(self.decode_sess.get_output_name(0)).numpy()
        return self._project_hidden(hidden)

    def transcribe(
        self, audio_input, prompt: Optional[str] = None, max_new_tokens: Optional[int] = None
    ) -> Tuple[str, int, float]:
        self.encoder_time = 0.0
        self.prefill_time = 0.0
        self.decode_time = 0.0
        self.ttft_time = 0.0
        e2e_start = time.time()
        audio_array = self._load_audio(audio_input)
        audio_duration = len(audio_array) / SAMPLING_RATE
        if max_new_tokens is None:
            max_new_tokens = min(65536, max(512, int(audio_duration * 10)))

        parts = []
        total_audio_tokens = 0
        n_chunks = max(1, (len(audio_array) + self.n_samples - 1) // self.n_samples)
        for i, start in enumerate(range(0, len(audio_array), self.n_samples)):
            chunk = audio_array[start : start + self.n_samples]
            token_len = _audio_token_length(len(chunk), self.hop_length, self.merge_size)
            logger.info(
                f"Processing Chunk {i + 1}/{n_chunks} ({len(chunk) / SAMPLING_RATE:.1f}s)"
            )
            features = self._extract_features(chunk)
            audio_embeds = self._run_encoder(features)
            if audio_embeds.ndim == 3:
                audio_embeds = audio_embeds[0]
            if audio_embeds.shape[0] < token_len:
                raise RuntimeError(
                    f"encoder returned {audio_embeds.shape[0]} tokens, need {token_len}"
                )
            parts.append(audio_embeds[:token_len])
            total_audio_tokens += token_len

        audio_embeds = np.concatenate(parts, axis=0)
        input_ids = self._prompt_ids(prompt, total_audio_tokens)
        pad_mask = input_ids == self.audio_token_id
        if int(pad_mask.sum()) != audio_embeds.shape[0]:
            raise RuntimeError(
                "audio embeddings and audio-pad positions do not match: "
                f"{audio_embeds.shape[0]} vs {int(pad_mask.sum())}"
            )
        token_embeds = self.embed_tokens(torch.from_numpy(input_ids)).detach().numpy()
        fused = token_embeds.copy()
        fused[pad_mask] = audio_embeds.astype(fused.dtype)
        if fused.shape[0] >= self.context_max_length:
            raise RuntimeError("prompt leaves no room in the decoder KV cache")

        logger.info("Running Llm...")
        next_id, valid_length = self._run_prefill(fused)
        self.ttft_time = time.time() - e2e_start
        generated: List[int] = []
        streamed = ""
        available = self.context_max_length - valid_length
        limit = min(int(max_new_tokens), available)
        for _ in range(limit):
            if next_id in self.eos_token_ids:
                break
            generated.append(next_id)
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            if text.startswith(streamed):
                delta = text[len(streamed) :]
                if delta and "\ufffd" not in delta:
                    print("\033[1;95m{}".format(delta), end="", flush=True)
                    streamed = text
            next_id = self._run_decode(next_id, valid_length)
            valid_length += 1
        remain = self.tokenizer.decode(generated, skip_special_tokens=True)
        if remain.startswith(streamed):
            remain = remain[len(streamed) :]
        if remain:
            print("\033[1;95m{}".format(remain), end="", flush=True)
        print("\033[0m")
        self.e2e_time = time.time() - e2e_start
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, len(generated), audio_duration


def show_statictic_info(
    inference: HmMossTranscribeDiarize, output_tokens: int, audio_duration: float
):
    logger.success(f"Encoder Time: {inference.encoder_time * 1000:.3f} ms")
    logger.success(f"Prefill Cost: {inference.prefill_time * 1000:.3f} ms")
    logger.success(f"Decode Cost: {inference.decode_time * 1000:.3f} ms")
    logger.success(
        f"Output {output_tokens} tokens, Decode Speed: {output_tokens / max(inference.decode_time, 1e-5):.2f} tokens/s"
    )
    logger.success(f"TTFT (Time to First Token): {inference.ttft_time * 1000:.3f} ms")
    logger.success(f"E2E Latency: {inference.e2e_time:.3f} seconds")
    logger.success(
        f"E2E TPS (End-to-End Tokens Per Second): "
        f"{output_tokens / max(inference.e2e_time, 1e-5):.2f} tokens/s"
    )
    rtf = inference.e2e_time / max(audio_duration, 1e-5)
    logger.success(f"RTF (Real-Time Factor): {rtf:.3f}")


def main(args):
    logger.info("Initializing MOSS-Transcribe-Diarize Inference via Tcim...")
    inference = HmMossTranscribeDiarize(args)
    result, out_tokens, audio_duration = inference.transcribe(
        args.audio, prompt=args.prompt, max_new_tokens=args.max_new_tokens
    )
    print("\n" + "=" * 60)
    print("Transcription Result:")
    print("=" * 60)
    print(result)
    print("=" * 60)
    show_statictic_info(inference, out_tokens, audio_duration)


if __name__ == "__main__":
    args = get_args()
    main(args)
