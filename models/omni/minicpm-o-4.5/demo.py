#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   MiniCPM-o-4.5 offline omni demo (text + speech) with HMM engines on XH2 via tcim_lite.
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
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from loguru import logger

from hmatc.utils.utils import first_not_none, get_model_configs, parse_context_length

from base_utils import (
    AUDIO_POOL_STEP,
    CFM_CFG_RATE,
    CFM_TIMESTEPS,
    EXAMPLES_MODE,
    FLOW_UP_RATE,
    TOKEN2WAV_HOP_LENGTH,
    TOKEN2WAV_SAMPLE_RATE,
    TTS_AUDIO_BOS_TOKEN_ID,
    TTS_EOS_CODE,
    TTS_REPETITION_PENALTY,
    TTS_REPETITION_WINDOW,
    TTS_TEMPERATURE,
    EngineRole,
    MiniCPMO45HmmBase,
    fmt_ms,
    fmt_tokens_per_s,
)
from token2wav_frontend import (
    HIFT_HARMONIC_COUNT,
    SPEECH_TOKENIZER_SAMPLE_RATE,
    hift_source,
    hift_stft,
    load_audio,
    load_hift_source_linear,
    merge_tts_byte_tokens,
    write_wav,
)

HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = str(SCRIPT_DIR / "config.yaml")
DEFAULT_MODEL_DIR = SCRIPT_DIR / "MiniCPM-o-4_5"
DEFAULT_HMQUANT_DIR = str(SCRIPT_DIR / "output" / HOUMO_TARGET / "hmquant")
DEFAULT_HMM_DIR = str(SCRIPT_DIR / "output" / HOUMO_TARGET)
DEFAULT_SAMPLE_DIR = SCRIPT_DIR / "sample_data"
DEFAULT_REF_AUDIO = str(DEFAULT_MODEL_DIR / "assets" / "system_ref_audio_2.wav")

SYSTEM_PROMPTS = {
    "zh": {
        "omni": "你是一个多模态助手。请结合图像和音频，准确、简洁地回答用户的问题。",
        "conv": "你是一个智能助手，可以接受语音和文本输入并输出语音和文本。请用自然、口语化的方式回答用户的问题，保持对话连贯。",
        "vlm": "你是一个视觉助手。请用一句简短的话描述图像中的主要内容，不要推测图像之外的信息。",
        "music": "你是一个音频助手。请分析音乐的风格、节奏和情感，不要编造听不到的内容。",
        "asr": "你是一个语音识别助手。请将语音准确转换为纯文本，不要添加解释。",
        "translate": "你是一个语音翻译助手。请将英文语音准确翻译成中文。",
        "llm": "你是一个智能助手。请准确、有条理地回答用户的问题。",
    },
    "en": {
        "omni": "You are a multimodal assistant. Answer accurately and concisely using the image and audio.",
        "conv": "You are a conversational assistant. Answer naturally and coherently using speech and text input.",
        "vlm": "You are a visual assistant. Describe the main image content briefly without inventing unseen details.",
        "music": "You are an audio assistant. Analyze the music without inventing details that cannot be heard.",
        "asr": "You are a speech recognition assistant. Convert the speech to plain text without extra explanation.",
        "translate": "You are a speech translation assistant. Translate the English speech into Chinese accurately.",
        "llm": "You are a helpful assistant. Answer the user's question accurately and clearly.",
    },
}

TTS_TEXT_EOS_TOKEN_ID = 151692
TTS_TOP_P = 0.85
TTS_TOP_K = 25
TTS_MIN_NEW_TOKENS = 50
# Audio codes per TTS text token, an upper estimate (Chinese speech measures
# about 10: ~1.5 characters per token, ~3.8 characters per second, 25 codes/s).
# A text whose estimated codes do not fit one TTS pass is split into segments.
TTS_CODES_PER_TEXT_TOKEN = 12
TTS_SENTENCE_PUNCTUATION = frozenset("。！？!?…")
TTS_PAUSE_PUNCTUATION = TTS_SENTENCE_PUNCTUATION | frozenset("，、；：,;:")
TOKEN2WAV_OVERLAP_TOKENS = 25


def format_performance_report(perf: Dict[str, Any]) -> str:
    """Format the timings of one chat turn and its speech output."""
    lines = ["=" * 72, "          MiniCPM-o-4.5 HMM Performance", "=" * 72]
    lines.append(
        f"Input: {int(perf.get('prompt_tokens', 0))} tokens | "
        f"Output: {int(perf.get('output_tokens', 0))} tokens (including stop tokens)"
    )
    lines.append("-" * 72)
    lines.append("Encoders (host preparation + synchronous execution):")
    if perf.get("visual_s", 0) > 0:
        lines.append(f"  Visual:       {fmt_ms(perf['visual_s'])}")
    if perf.get("audio_s", 0) > 0:
        lines.append(f"  Audio:        {fmt_ms(perf['audio_s'])}")
    lines.append("LLM:")
    lines.append(
        f"  Prefill:      {fmt_ms(perf.get('prefill_s', 0))} | "
        f"{fmt_tokens_per_s(int(perf.get('prompt_tokens', 0)), perf.get('prefill_s', 0))}"
    )
    lines.append(f"  TTFT:         {fmt_ms(perf.get('ttft_s', 0))}")
    decode_tokens = int(perf.get("decode_tokens", 0))
    decode_s = float(perf.get("decode_s", 0))
    lines.append(
        f"  Decode:       {fmt_ms(decode_s)} | "
        f"TPOT: {fmt_ms(decode_s / decode_tokens) if decode_tokens else 'n/a'} | "
        f"{fmt_tokens_per_s(decode_tokens, decode_s)}"
    )
    if perf.get("tts_s", 0) > 0:
        lines.append("TTS / Token2Wav:")
        lines.append(f"  TTS + prompt: {fmt_ms(perf['tts_s'])} | {perf.get('speech_codes', 0)} codes")
        lines.append(f"  Token2Wav:    {fmt_ms(perf.get('token2wav_s', 0))}")
        audio_s = float(perf.get("audio_duration_s", 0))
        total_speech_s = float(perf.get("tts_s", 0)) + float(perf.get("token2wav_s", 0))
        if audio_s > 0:
            rtf = total_speech_s / audio_s
            speed = f"{1 / rtf:.2f}x real-time" if rtf > 0 else "n/a"
            lines.append(f"  Audio:        {audio_s:.2f} s | RTF: {rtf:.3f} ({speed})")
    lines.append("-" * 72)
    lines.append(f"E2E:          {fmt_ms(perf.get('e2e_s', 0))}")
    lines.append("Note: E2E sums chat + speech stages, excluding model load and output file writes;")
    lines.append("reference audio reads are included. TTFT is measured to prefill completion.")
    lines.append("=" * 72)
    return "\n".join(lines)


ENGINE_ROLES: Tuple[EngineRole, ...] = (
    EngineRole("visual", "mm"),
    EngineRole("audio", "mm"),
    EngineRole("prefill", "llm"),
    EngineRole("decode", "llm"),
    EngineRole("tts_prefill", "speech", speech=True),
    EngineRole("tts_decode", "speech", speech=True),
    EngineRole("speaker", "speech", speech=True),
    EngineRole("speech2tokenizer", "speech", speech=True),
    EngineRole("token2wav_flow_frontend", "speech", speech=True),
    EngineRole("token2wav_flow_decoder", "speech", speech=True),
    EngineRole("token2wav_hift_part1", "speech", speech=True),
    EngineRole("token2wav_hift_part2", "speech", speech=True),
)


# ═══════════════════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════════════════
def get_args() -> argparse.Namespace:
    # fmt: off
    p = argparse.ArgumentParser(description="MiniCPM-o-4.5 xh2 HMM demo (tcim_lite)")
    p.add_argument("--config", dest="config_path", type=str, default=DEFAULT_CONFIG_PATH,
                   help="path to config.yaml")
    p.add_argument("--model_name", dest="model_name", type=str, default=None,
                   help="model name")
    p.add_argument("--model_size", dest="model_size", type=str, default=None,
                   help="model size")
    p.add_argument("--model_dir", dest="model_dir", type=str, default=None,
                   help="hf model dir (processor / tokenizer)")
    p.add_argument("--embedding_path", dest="embedding_path", type=str,
                   default=DEFAULT_HMQUANT_DIR,
                   help="houmo embedding weight path (hmquant dir)")
    p.add_argument("--visual_path", dest="visual_path", type=str, default=None,
                   help="houmo visual model path")
    p.add_argument("--audio_path", dest="audio_path", type=str, default=None,
                   help="houmo audio model path")
    p.add_argument("--prefill_path", dest="prefill_path", type=str, default=None,
                   help="houmo llm prefill model path")
    p.add_argument("--decode_path", dest="decode_path", type=str, default=None,
                   help="houmo llm decode model path")
    p.add_argument("--tts_prefill_path", dest="tts_prefill_path", type=str, default=None,
                   help="houmo tts prefill model path")
    p.add_argument("--tts_decode_path", dest="tts_decode_path", type=str, default=None,
                   help="houmo tts decode model path")
    p.add_argument("--speaker_path", dest="speaker_path", type=str, default=None,
                   help="houmo speaker (campplus) model path")
    p.add_argument("--speech2tokenizer_path", dest="speech2tokenizer_path", type=str,
                   default=None, help="houmo speech tokenizer model path")
    p.add_argument("--token2wav_flow_frontend_path", dest="token2wav_flow_frontend_path",
                   type=str, default=None, help="houmo token2wav flow frontend path")
    p.add_argument("--token2wav_flow_decoder_path", dest="token2wav_flow_decoder_path",
                   type=str, default=None, help="houmo token2wav flow decoder path")
    p.add_argument("--token2wav_hift_part1_path", dest="token2wav_hift_part1_path",
                   type=str, default=None, help="houmo token2wav hift part1 path")
    p.add_argument("--token2wav_hift_part2_path", dest="token2wav_hift_part2_path",
                   type=str, default=None, help="houmo token2wav hift part2 path")
    p.add_argument("--run_device_num", type=int, default=1, choices=[1, 2],
                   help="run device number; 1 loads all engines on device_id and "
                        "shares one WeightManager, 2 splits LLM from other engines")
    p.add_argument("--device_id", dest="device_id", type=int, default=0,
                   help="Houmo device index")
    p.add_argument("--generate_audio", action=argparse.BooleanOptionalAction,
                   dest="generate_audio", default=True,
                   help="generate speech with the TTS + Token2Wav engines")
    p.add_argument("--output_dir", dest="output_dir", type=str,
                   default=str(SCRIPT_DIR / "demo_output"),
                   help="output dir for generated text and audio")
    p.add_argument("--example_idx", dest="example_idx", type=int, default=0,
                   choices=list(EXAMPLES_MODE),
                   help="example mode: 0(omni), 1(conv), 2(vlm), 3(music), 4(asr), 5(translate), 6(llm)")
    p.add_argument("--data_dir", dest="data_dir", type=str, default=str(DEFAULT_SAMPLE_DIR),
                   help="local sample_data directory for the built-in examples")
    p.add_argument("--image", dest="image", type=str, default=None,
                   help="demo image path")
    p.add_argument("--audio", dest="audio", type=str, default=None,
                   help="demo audio path")
    p.add_argument("--question", dest="question", type=str, default=None,
                   help="user question appended after the media contents")
    p.add_argument("--system_prompt", type=str, default=None,
                   help="LLM system prompt: omitted selects a mode default; empty string disables it")
    p.add_argument("--ref_audio", dest="ref_audio", type=str, default=DEFAULT_REF_AUDIO,
                   help="reference voice wav for the system prompt and TTS; empty/None clones the "
                        "input audio instead (vlm has no input audio and needs a reference)")
    p.add_argument("--language", dest="language", type=str, default="zh",
                   choices=["zh", "en"], help="System prompt language")
    p.add_argument("--output_audio_path", dest="output_audio_path", type=str,
                   default=None, help="generated wav path of the last turn (default: <output_dir>/<mode>_output.wav)")
    p.add_argument("--max_new_tokens", dest="max_new_tokens", type=int, default=2048,
                   help="llm text decode cap")
    p.add_argument("--tts_max_new_tokens", dest="tts_max_new_tokens", type=int,
                   default=2048, help="tts audio code decode cap per TTS pass; a longer text is "
                                      "split into segments at punctuation, each its own pass")
    p.add_argument("--tts_do_sample", action=argparse.BooleanOptionalAction,
                   dest="tts_do_sample", default=True,
                   help="sample audio codes (HF default); --no-tts_do_sample for greedy")
    p.add_argument("--seed", dest="seed", type=int, default=0,
                   help="seed for TTS code sampling and Token2Wav noise")
    args = p.parse_args()
    # fmt: on

    default_model_size, default_model_name, model_configs = get_model_configs(args.config_path)
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})

    if args.model_dir is None:
        repo_ids = model_config.get("modelscope_repo", [])
        if repo_ids:
            args.model_dir = str(SCRIPT_DIR / repo_ids[0].rsplit("/", maxsplit=1)[-1])
        else:
            args.model_dir = str(DEFAULT_MODEL_DIR)
        if not os.path.isdir(args.model_dir):
            args.model_dir = str(DEFAULT_MODEL_DIR)
    # config.yaml values are the compile-time contract; the engines are the
    # runtime truth, so these are only used to cross-check what is loaded.
    args.prefill_length = model_config.get("prefill_length", 256)
    args.context_length = parse_context_length(model_config.get("context_length", "4k"))
    args.max_slice_nums = model_config.get("max_slice_nums", 1)

    prefix = f"{args.model_name}-{args.model_size}"
    for role in ENGINE_ROLES:
        attr = f"{role.name}_path"
        if getattr(args, attr, None) is None:
            setattr(args, attr, os.path.join(DEFAULT_HMM_DIR, f"{prefix}_{role.name}.hmm"))

    args.data_dir = str(Path(args.data_dir).resolve())
    if args.ref_audio is None or args.ref_audio.strip().lower() in ("", "none"):
        args.ref_audio = None
    return args


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def build_tts_system_prompt(ref_audio_path: str, language: str = "zh") -> Dict[str, Any]:
    """Voice-cloning system message for omni TTS mode.

    Reproduces ``MiniCPMO.get_sys_prompt(mode="omni")``: the reference waveform is
    embedded between a prefix and suffix instruction so the reply adopts that
    voice. Inlined rather than instantiating the HF model for one staticmethod.
    """
    waveform = load_audio(ref_audio_path, SPEECH_TOKENIZER_SAMPLE_RATE).numpy()
    if language == "zh":
        prefix = "模仿音频样本的音色并生成新的内容。"
        suffix = "请用这种声音风格来为用户提供帮助。 请认真、高质量地回复用户的问题。 请用高自然度的方式和用户聊天。"
    else:
        prefix = "Clone the voice in the provided audio prompt."
        suffix = "As an assistant, you will speak using this voice style."
    return {"role": "system", "content": [prefix, waveform, suffix]}


def build_system_message(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """Select the LLM system message.

    Explicit text replaces the entire system message; an empty override disables
    it. The reference voice is embedded only for speech output.
    """
    if args.system_prompt is not None:
        return {"role": "system", "content": [args.system_prompt]} if args.system_prompt else None
    mode = EXAMPLES_MODE[args.example_idx]
    text = SYSTEM_PROMPTS[args.language][mode]
    text += " 请用中文回答。" if args.language == "zh" else " Respond in English."
    if args.generate_audio:
        text += (
            "回答将转换为语音，请使用自然、适合朗读的表达。"
            if args.language == "zh" else " Use natural wording suitable for spoken replies."
        )
    if args.generate_audio and args.ref_audio:
        message = build_tts_system_prompt(args.ref_audio, args.language)
        message["content"].insert(0, text)
        return message
    return {"role": "system", "content": [text]}


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════════
class MiniCPMO45HmmPipeline(MiniCPMO45HmmBase):
    """Offline omni pipeline over the compiled HMM engines."""

    ENGINE_ROLES = ENGINE_ROLES

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.terminators = {
            self.tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")
        }
        self.tts_eos_token_id = self.tokenizer.tts_end_id
        self.last_stage_times: Dict[str, float] = {}
        self._init_noise()

    # ───────────────────────────── engine metadata ────────────────────────── #
    def _init_engine_meta(self) -> None:
        super()._init_engine_meta()
        audio_infos = self.input_infos["audio"]
        self.audio_batch = int(audio_infos["input_features"].shape[0])
        self.audio_mel_frames = int(audio_infos["input_features"].shape[-1])
        self.audio_mask_size = int(audio_infos["audio_attention_mask"].shape[-1])

        if self.args.prefill_length != self.prefill_chunk:
            logger.warning(
                f"config.yaml prefill_length={self.args.prefill_length} differs from the "
                f"compiled engine chunk {self.prefill_chunk}; using the engine value"
            )
        if self.args.context_length != self.llm_context_length:
            logger.warning(
                f"config.yaml context_length={self.args.context_length} differs from the "
                f"compiled LLM cache capacity {self.llm_context_length}; using the engine value"
            )
        logger.info(
            f"  LLM: prefill_chunk={self.prefill_chunk} ctx={self.llm_context_length} "
            f"hidden={self.hidden_dims} cache_dtype={self.cache_state['prefill'].dtype}"
        )
        logger.info(
            f"  MM: patches={self.vision_max_patches} audio_batch={self.audio_batch} "
            f"mel_frames={self.audio_mel_frames}"
        )
        if not self.generate_audio:
            return

        frontend_infos = self.input_infos["token2wav_flow_frontend"]
        self.flow_token_capacity = int(frontend_infos["tokens"].shape[1])
        self.flow_mel_capacity = int(frontend_infos["prompt_feat"].shape[1])
        decoder_x_shape = tuple(int(d) for d in self.input_infos["token2wav_flow_decoder"]["x"].shape)
        # The decoder runs the CFG conditional/unconditional halves as batch 2, so
        # the ODE state and its initial noise are single-batch.
        self.flow_noise_shape = (1, decoder_x_shape[1], decoder_x_shape[2])
        # The source noise covers ``frame_capacity - 1`` frames, as the workflow draws it.
        self.hift_source_length = (self.hift_frame_capacity - 1) * TOKEN2WAV_HOP_LENGTH
        self.hift_source_linear = load_hift_source_linear(self.args.model_dir)
        logger.info(
            f"  TTS: chunk={self.tts_prefill_chunk} ctx={self.tts_context_length}; "
            f"Token2Wav: flow_tokens={self.flow_token_capacity} flow_mel={self.flow_mel_capacity} "
            f"hift_frames={self.hift_frame_capacity}"
        )

    def _init_noise(self) -> None:
        """Draw the Token2Wav flow / HiFT noise, seeded for reproducibility."""
        if not self.generate_audio:
            return
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(self.args.seed))
        self.flow_noise = torch.randn(self.flow_noise_shape, generator=generator).to(torch.float16)
        phase_noise = torch.rand((1, HIFT_HARMONIC_COUNT), generator=generator)
        phase_noise[:, 0] = 0
        self.hift_phase_noise = phase_noise.to(torch.float16)
        self.hift_source_noise = torch.randn(
            (1, self.hift_source_length, HIFT_HARMONIC_COUNT), generator=generator
        ).to(torch.float16)

    # ───────────────────────────── prompt build ───────────────────────────── #
    def _build_prompt(
        self, messages: Sequence[Dict[str, Any]], use_tts_template: bool
    ) -> Tuple[str, List[Any], List[np.ndarray], List[int]]:
        """Render the omni chat prompt and collect the media in message order.

        Mirrors ``MiniCPMO.chat``: each PIL image becomes ``<image>./</image>``,
        each waveform becomes ``<audio>./</audio>``, and omni mode concatenates
        the placeholders without newlines so frames and audio stay interleaved.
        ``audio_parts`` records the owning message index, which makes the
        processor merge one turn's per-second segments into a continuous track.
        """
        from PIL import Image

        images: List[Any] = []
        audios: List[np.ndarray] = []
        audio_parts: List[int] = []
        rendered: List[Dict[str, str]] = []
        for index, message in enumerate(messages):
            content = message["content"]
            if isinstance(content, str):
                content = [content]
            chunks: List[str] = []
            for item in content:
                if isinstance(item, Image.Image):
                    images.append(item)
                    chunks.append("<image>./</image>")
                elif isinstance(item, np.ndarray):
                    audios.append(item)
                    audio_parts.append(index)
                    chunks.append("<audio>./</audio>")
                    use_tts_template = True
                elif isinstance(item, str):
                    chunks.append(item)
                else:
                    raise TypeError(f"Unsupported omni content type: {type(item)}")
            rendered.append({"role": message["role"], "content": "".join(chunks)})

        prompt = self.tokenizer.apply_chat_template(
            rendered,
            tokenize=False,
            add_generation_prompt=True,
            use_tts_template=use_tts_template,
            enable_thinking=False,
        )
        return prompt, images, audios, audio_parts

    def _preprocess(self, messages: Sequence[Dict[str, Any]], use_tts_template: bool):
        prompt, images, audios, audio_parts = self._build_prompt(messages, use_tts_template)
        return self.processor(
            [prompt],
            [images] if images else None,
            [audios] if audios else None,
            [audio_parts] if audios else None,
            max_slice_nums=self.args.max_slice_nums,
            use_image_id=False,
            stream_input=False,
            return_tensors="pt",
            max_length=self.llm_context_length,
        )

    # ─────────────────────────────── audio stage ──────────────────────────── #
    def _audio_token_counts(self, feature_lens: torch.Tensor) -> torch.Tensor:
        """CNN + avg-pool output length per audio segment (HF formula)."""
        lengths_after_cnn = (feature_lens - 1) // 2 + 1
        return (lengths_after_cnn - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1

    def run_audio(self, audio_features: torch.Tensor, feature_lens: torch.Tensor) -> torch.Tensor:
        """Encode the mel segments, padding to the engine's static batch.

        The mask is the HF padding mask (``-inf`` on padded frames) expanded to
        ``[batch, 1, seq, seq]``, matching the exported static audio graph.
        """
        segments = int(audio_features.shape[0])
        max_seq = (self.audio_mel_frames - 1) // 2 + 1
        if max_seq != self.audio_mask_size:
            raise RuntimeError(
                f"audio mask size mismatch: engine expects {self.audio_mask_size}, computed {max_seq}"
            )
        seq_range = torch.arange(max_seq, dtype=feature_lens.dtype).unsqueeze(0).expand(segments, max_seq)
        padding_mask = seq_range >= ((feature_lens - 1) // 2 + 1).unsqueeze(1)
        attention_mask = torch.zeros((segments, 1, max_seq, max_seq), dtype=torch.float16)
        attention_mask.masked_fill_(
            padding_mask.view(segments, 1, 1, max_seq).expand(segments, 1, max_seq, max_seq),
            torch.finfo(torch.float16).min,
        )

        outputs = []
        for start in range(0, segments, self.audio_batch):
            features = audio_features[start : start + self.audio_batch]
            mask = attention_mask[start : start + self.audio_batch]
            valid = int(features.shape[0])
            if valid < self.audio_batch:
                pad = self.audio_batch - valid
                features = torch.cat([features, features.new_zeros((pad, *features.shape[1:]))])
                mask = torch.cat([mask, mask.new_zeros((pad, *mask.shape[1:]))])
            feed = {"input_features": features, "audio_attention_mask": mask}
            output = torch.from_numpy(self._run_engine("audio", feed)[0])
            outputs.append(output[:valid])
        # [num_segments, max_audio_tokens, hidden]
        return torch.cat(outputs, dim=0)

    # ────────────────────────────── embeds assembly ───────────────────────── #
    def build_inputs_embeds(self, inputs) -> torch.Tensor:
        """Embed the prompt and scatter the vision/audio features into it."""
        input_ids = inputs["input_ids"].long()
        inputs_embeds = torch.nn.functional.embedding(input_ids, self.token_embedding)

        pixel_values = inputs["pixel_values"][0]
        if len(pixel_values) > 0:
            started = time.perf_counter()
            vision_embeds = self.run_visual(pixel_values, inputs["tgt_sizes"][0]).to(
                inputs_embeds.dtype
            )
            self.last_stage_times["visual_s"] = time.perf_counter() - started
            image_bound = inputs["image_bound"][0]
            if int(image_bound.shape[0]) != int(vision_embeds.shape[0]):
                raise RuntimeError(
                    f"image placeholder count {int(image_bound.shape[0])} != vision slices "
                    f"{int(vision_embeds.shape[0])}"
                )
            for index, (start, end) in enumerate(image_bound.tolist()):
                span = end - start
                if span != int(vision_embeds.shape[1]):
                    raise RuntimeError(
                        f"image placeholder span {span} != vision tokens {int(vision_embeds.shape[1])}"
                    )
                inputs_embeds[0, start:end] = vision_embeds[index]
            logger.info(
                f"Visual: {int(vision_embeds.shape[0])} slices x {int(vision_embeds.shape[1])} tokens"
            )

        audio_features = inputs["audio_features"]
        if len(audio_features) > 0:
            started = time.perf_counter()
            feature_lens = torch.hstack(inputs["audio_feature_lens"]).to(torch.int32)
            audio_embeds = self.run_audio(audio_features, feature_lens).to(inputs_embeds.dtype)
            self.last_stage_times["audio_s"] = time.perf_counter() - started
            token_counts = self._audio_token_counts(feature_lens).tolist()
            # Trim each segment to its real token count, then lay the tokens over
            # the prompt's placeholder spans in order: the spans are per-second
            # chunks of the merged track, so one segment usually covers several
            # bounds (the HF ``get_omni_embedding`` flat path).
            flat_embeds = torch.cat(
                [audio_embeds[index, : token_counts[index]] for index in range(audio_embeds.shape[0])],
                dim=0,
            )
            audio_bounds = inputs["audio_bounds"][0]
            total_span = sum(int(end) - int(start) for start, end in audio_bounds.tolist())
            if int(flat_embeds.shape[0]) != total_span:
                raise RuntimeError(
                    f"audio token count {int(flat_embeds.shape[0])} != placeholder span total {total_span}"
                )
            offset = 0
            for start, end in audio_bounds.tolist():
                span = end - start
                inputs_embeds[0, start:end] = flat_embeds[offset : offset + span]
                offset += span
            logger.info(
                f"Audio: {int(flat_embeds.shape[0])} tokens over {len(audio_bounds)} placeholders"
            )

        return inputs_embeds

    # ──────────────────────────────── LLM stages ──────────────────────────── #
    def run_text_prefill(
        self, inputs_embeds: torch.Tensor, collect_hidden: bool
    ) -> Tuple[np.ndarray, int, List[torch.Tensor]]:
        """Chunked prefill over the device KV cache.

        The cache is zeroed first (see ``_reset_decoder_cache``), then each chunk
        is fed with ``(valid_length, current_length)`` so the engine appends into
        the resident buffers; decode later continues from them through the
        prefill->decode binding.
        """
        self._reset_decoder_cache("prefill")
        prompt_len = int(inputs_embeds.shape[1])
        if prompt_len > self.llm_context_length:
            raise ValueError(
                f"prompt_len={prompt_len} exceeds the compiled LLM context {self.llm_context_length}"
            )
        chunk = self.prefill_chunk
        num_chunks = (prompt_len + chunk - 1) // chunk
        logger.info(f"LLM prefill: seq_len={prompt_len}, chunk={chunk}, chunks={num_chunks}")

        logits = None
        hidden_states: List[torch.Tensor] = []
        past_length = 0
        for index in range(num_chunks):
            start = index * chunk
            end = min(start + chunk, prompt_len)
            valid = end - start
            chunk_embeds = torch.zeros((1, chunk, self.hidden_dims), dtype=torch.float16)
            chunk_embeds[:, :valid, :] = inputs_embeds[:, start:end, :]
            feed = {
                "input_1": chunk_embeds,
                "valid_length": np.array([past_length], dtype=np.int32),
                "current_length": np.array([valid], dtype=np.int32),
            }
            outputs = self._run_engine("prefill", feed, num_outputs=2 if collect_hidden else 1)
            logits = outputs[0]
            if collect_hidden:
                hidden = torch.from_numpy(outputs[1]).to(torch.float16)
                if hidden.ndim == 2:
                    hidden = hidden.unsqueeze(0)
                hidden_states.append(hidden[:, :valid, :])
            past_length += valid
        return logits, past_length, hidden_states

    def run_text_decode(
        self,
        logits: np.ndarray,
        past_length: int,
        max_new_tokens: int,
        hidden_states: Optional[List[torch.Tensor]] = None,
    ) -> List[int]:
        """Greedy single-step decode over the shared device KV cache."""
        next_token = int(np.argmax(np.asarray(logits, dtype=np.float32).reshape(-1)))
        generated = [next_token]
        valid_length = past_length

        for _ in range(max_new_tokens - 1):
            if next_token in self.terminators or next_token == self.tts_eos_token_id:
                break
            if valid_length + 1 > self.llm_context_length:
                logger.warning(f"LLM KV cache full at length {valid_length}")
                break
            feed = {
                "input_1": self.token_embedding[next_token].reshape(1, 1, -1),
                "valid_length": np.array([valid_length], dtype=np.int32),
                "current_length": np.array([1], dtype=np.int32),
            }
            outputs = self._run_engine(
                "decode", feed, num_outputs=2 if hidden_states is not None else 1
            )
            if hidden_states is not None:
                hidden = torch.from_numpy(outputs[1]).to(torch.float16)
                if hidden.ndim == 2:
                    hidden = hidden.unsqueeze(0)
                hidden_states.append(hidden)
            next_token = int(np.argmax(np.asarray(outputs[0], dtype=np.float32).reshape(-1)))
            generated.append(next_token)
            valid_length += 1
        return generated

    def decode_text(self, token_ids: Sequence[int]) -> str:
        """Strip the terminator/TTS markers, then detokenize (HF ``_decode_text``)."""
        ids = [token for token in token_ids if token != 0]
        while ids and (ids[-1] in self.terminators or ids[-1] == self.tts_eos_token_id):
            ids = ids[:-1]
        return self.tokenizer.decode(ids).split("<|tts_eos|>")[0]

    # ───────────────────────────── TTS: audio codes ───────────────────────── #
    def _tts_bound(self, full_sequence: Sequence[int]) -> Tuple[int, Optional[int]]:
        """Locate the TTS conditioning span in the full token sequence.

        Mirrors ``MiniCPMO.chat``: the span starts one token after the last
        ``<|tts_bos|>`` and ends at the last ``<|tts_eos|>``; ``None`` means "to
        the end" when generation stopped without emitting one.
        """
        bos = [i + 1 for i, token in enumerate(full_sequence) if token == self.tokenizer.tts_start_id]
        eos = [i for i, token in enumerate(full_sequence) if token == self.tts_eos_token_id]
        return (bos[-1] if bos else -1), (eos[-1] if eos else None)

    def _ends_with(self, token_id: int, punctuation: frozenset) -> bool:
        text = self.tokenizer.decode([token_id]).rstrip()
        return bool(text) and text[-1] in punctuation

    def split_tts_span(
        self,
        full_sequence: Sequence[int],
        hidden_states: torch.Tensor,
        tts_bound: Tuple[int, Optional[int]],
    ) -> List[Tuple[int, Optional[int]]]:
        """Split a TTS span too long for one pass into segments at punctuation.

        One pass holds the condition and every code in the TTS cache, and stops
        at ``--tts_max_new_tokens``; a longer text loses its tail unspoken. Such
        a span is cut into about equal segments, preferably after a sentence end,
        else after a pause punctuation, and each segment is spoken as a complete
        official TTS input (text, text_eos, audio_bos) until its EOS. The voice
        comes from the shared Token2Wav prompt, and a fresh TTS start falls on a
        pause of the text. A span that fits is returned unchanged.
        """
        start, end = tts_bound
        if start < 0:
            return [tts_bound]
        stop = min(len(full_sequence) if end is None else end, int(hidden_states.shape[1]))
        budget = min(
            (self.tts_context_length - 2) // (TTS_CODES_PER_TEXT_TOKEN + 1),
            self.args.tts_max_new_tokens // TTS_CODES_PER_TEXT_TOKEN,
        )
        total = stop - start
        if budget <= 0 or total <= budget:
            return [tts_bound]
        target = math.ceil(total / math.ceil(total / budget))
        segments: List[Tuple[int, Optional[int]]] = []
        begin = start
        while stop - begin > budget:
            limit = begin + budget
            cut = None
            for punctuation in (TTS_SENTENCE_PUNCTUATION, TTS_PAUSE_PUNCTUATION):
                cuts = [
                    index + 1
                    for index in range(begin + target // 2, limit)
                    if self._ends_with(full_sequence[index], punctuation)
                ]
                if cuts:
                    cut = min(cuts, key=lambda value: abs(value - begin - target))
                    break
            if cut is None:
                # No punctuation: cut at the budget, outside a byte-fragment character.
                cut = limit
                while cut > begin + 1 and "\ufffd" in self.tokenizer.decode([full_sequence[cut - 1]]):
                    cut -= 1
            segments.append((begin, cut))
            begin = cut
        segments.append((begin, stop))
        logger.info(
            f"TTS text of {total} tokens exceeds {budget} tokens per pass; "
            f"split into {len(segments)} segments at punctuation"
        )
        return segments

    def build_tts_inputs(
        self,
        full_sequence: Sequence[int],
        hidden_states: torch.Tensor,
        tts_bound: Tuple[int, Optional[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the TTS prefill ``inputs_embeds`` / semantic states / mask.

        HF computes ``emb_text(tokens) + normalize(projector_semantic(hidden))`` on
        the host. The compiled engine bakes ``projector_semantic`` and the L2
        normalization in and adds the result itself, so the two terms stay
        separate here: token embeddings go to ``inputs_embeds`` and the raw LLM
        hidden states to ``semantic_hidden_states``. The trailing text_eos /
        audio_bos positions carry no semantic term, which the mask zeroes.
        """
        start, end = tts_bound
        if start < 0:
            raise RuntimeError("TTS requires a <|tts_bos|> token; enable the tts chat template")
        stop = len(full_sequence) if end is None else end
        if stop <= start:
            raise RuntimeError(f"empty TTS span [{start}, {stop})")
        if stop > int(hidden_states.shape[1]):
            # The final generated token (a terminator) has no hidden state, the
            # same off-by-one HF lives with; clamp instead of failing.
            stop = int(hidden_states.shape[1])

        # Byte-fragment characters are merged first (see merge_tts_byte_tokens).
        merged_ids, positions, _ = merge_tts_byte_tokens(self.tokenizer, full_sequence[start:stop])
        token_ids = torch.tensor(merged_ids, dtype=torch.long)
        text_embeds = torch.nn.functional.embedding(token_ids, self.tts_text_embedding).unsqueeze(0)
        semantic = hidden_states[:, [start + index for index in positions], :].to(text_embeds.dtype)

        tail_ids = torch.tensor([TTS_TEXT_EOS_TOKEN_ID, TTS_AUDIO_BOS_TOKEN_ID], dtype=torch.long)
        tail_embeds = torch.nn.functional.embedding(tail_ids, self.tts_text_embedding).unsqueeze(0)
        tail_length = int(tail_embeds.shape[1])

        inputs_embeds = torch.cat([text_embeds, tail_embeds], dim=1)
        semantic = torch.cat([semantic, semantic.new_zeros((1, tail_length, semantic.shape[-1]))], dim=1)
        semantic_mask = torch.ones((1, int(inputs_embeds.shape[1]), 1), dtype=inputs_embeds.dtype)
        semantic_mask[:, -tail_length:, :] = 0
        return inputs_embeds, semantic, semantic_mask

    def _sample_audio_code(self, logits: np.ndarray, generated: Sequence[int], step: int) -> int:
        """Sample one audio code, reproducing the HF TTS sampling pipeline.

        Order matches ``MiniCPMTTS.generate`` + ``gen_logits``: temperature, then
        (from the second code onwards) the repetition penalty over the last
        ``TTS_REPETITION_WINDOW`` codes followed by top-p and top-k, each keeping
        at least 3 candidates, then EOS suppression below ``TTS_MIN_NEW_TOKENS``,
        then multinomial. The first code is drawn from the temperature-scaled
        distribution, as HF does for the ``audio_bos`` step.
        """
        scores = torch.from_numpy(np.asarray(logits, dtype=np.float32)).reshape(-1).clone()
        scores /= TTS_TEMPERATURE

        if generated:
            if TTS_REPETITION_PENALTY != 1.0:
                window = torch.tensor(list(generated[-TTS_REPETITION_WINDOW:]), dtype=torch.long)
                frequency = torch.bincount(window, minlength=scores.shape[0]).to(scores.dtype)
                alpha = torch.pow(torch.tensor(TTS_REPETITION_PENALTY), frequency)
                # Negative scores are penalized by multiplying, positive by dividing.
                scores = torch.where(scores < 0, scores * alpha, scores / alpha)
            if TTS_TOP_P is not None and TTS_TOP_P < 1.0:
                ordered, indices = torch.sort(scores, descending=False)
                cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
                remove = cumulative <= (1 - TTS_TOP_P)
                remove[-3:] = False  # min_tokens_to_keep=3
                scores[indices[remove]] = -float("inf")
            if TTS_TOP_K is not None and TTS_TOP_K > 0:
                keep = max(TTS_TOP_K, 3)
                if keep < scores.shape[0]:
                    threshold = torch.topk(scores, keep).values[-1]
                    scores[scores < threshold] = -float("inf")

        if step < TTS_MIN_NEW_TOKENS:
            scores[TTS_EOS_CODE] = -float("inf")

        if not self.args.tts_do_sample:
            return int(torch.argmax(scores).item())
        probabilities = torch.softmax(scores, dim=-1)
        if not torch.isfinite(probabilities).all() or float(probabilities.sum()) <= 0:
            return int(torch.argmax(scores).item())
        return int(torch.multinomial(probabilities, num_samples=1).item())

    def generate_audio_codes(
        self,
        inputs_embeds: torch.Tensor,
        semantic: torch.Tensor,
        semantic_mask: torch.Tensor,
        max_new_tokens: int,
    ) -> List[int]:
        """Prefill the TTS condition, then autoregressively sample audio codes.

        Uses the same device-resident KV cache contract as the LLM pair: reset,
        chunked prefill, then single-step decode continuing from the shared
        buffers.
        """
        self._reset_decoder_cache("tts_prefill")
        condition_length = int(inputs_embeds.shape[1])
        chunk = self.tts_prefill_chunk
        if condition_length + max_new_tokens > self.tts_context_length:
            max_new_tokens = self.tts_context_length - condition_length
            logger.warning(f"clamped tts_max_new_tokens to {max_new_tokens} by the TTS cache capacity")

        num_chunks = (condition_length + chunk - 1) // chunk
        logger.info(f"TTS prefill: condition_len={condition_length}, chunk={chunk}, chunks={num_chunks}")

        logits = None
        past_length = 0
        for index in range(num_chunks):
            start = index * chunk
            end = min(start + chunk, condition_length)
            valid = end - start
            pad = chunk - valid
            feed = {
                "input_1": torch.nn.functional.pad(inputs_embeds[:, start:end, :], (0, 0, 0, pad)),
                "valid_length": np.array([past_length], dtype=np.int32),
                "current_length": np.array([valid], dtype=np.int32),
                "attention_mask": self._tts_attention_mask(past_length, valid, chunk),
                "semantic_hidden_states": torch.nn.functional.pad(
                    semantic[:, start:end, :], (0, 0, 0, pad)
                ),
                "semantic_mask": torch.nn.functional.pad(semantic_mask[:, start:end, :], (0, 0, 0, pad)),
            }
            logits = self._run_engine("tts_prefill", feed)[0]
            past_length += valid

        codes: List[int] = []
        zero_semantic = torch.zeros((1, 1, self.tts_semantic_size), dtype=torch.float16)
        zero_mask = torch.zeros((1, 1, 1), dtype=torch.float16)
        for step in range(max_new_tokens):
            code = self._sample_audio_code(logits, codes, step)
            if code == TTS_EOS_CODE:
                break
            codes.append(code)
            if past_length + 1 > self.tts_context_length:
                logger.warning("TTS cache is full; stopping code generation")
                break
            feed = {
                "input_1": self.tts_code_embedding[code].reshape(1, 1, -1),
                "valid_length": np.array([past_length], dtype=np.int32),
                "current_length": np.array([1], dtype=np.int32),
                "attention_mask": self._tts_attention_mask(past_length, 1, 1),
                "semantic_hidden_states": zero_semantic,
                "semantic_mask": zero_mask,
            }
            logits = self._run_engine("tts_decode", feed)[0]
            past_length += 1
        else:
            logger.warning(f"TTS hit tts_max_new_tokens={max_new_tokens} without an EOS code")

        logger.info(f"TTS generated {len(codes)} audio codes")
        return codes

    # ──────────────────────── Token2Wav: codes -> wav ─────────────────────── #
    def run_flow(
        self,
        codes: Sequence[int],
        prompt_tokens: torch.Tensor,
        speaker_embedding: torch.Tensor,
        prompt_mel: torch.Tensor,
    ) -> torch.Tensor:
        """Token -> mel through the flow frontend and the CFM decoder. [1, 80, T]."""
        generated = torch.tensor([list(codes)], dtype=torch.int32)
        tokens = torch.cat([prompt_tokens, generated], dim=1)
        token_length = int(tokens.shape[1])
        if token_length > self.flow_token_capacity:
            raise RuntimeError(
                f"flow token length {token_length} exceeds compiled capacity {self.flow_token_capacity}"
            )
        prompt_frames = int(prompt_mel.shape[1])
        output_mel_length = token_length * FLOW_UP_RATE - prompt_frames
        if output_mel_length <= 0:
            raise RuntimeError("Token2Wav generated mel length must be positive")

        feed = {
            "tokens": torch.nn.functional.pad(tokens, (0, self.flow_token_capacity - token_length)),
            "token_length": np.array([token_length], dtype=np.int32),
            "prompt_feat": torch.nn.functional.pad(
                prompt_mel, (0, 0, 0, self.flow_mel_capacity - prompt_frames)
            ),
            "prompt_feat_length": np.array([prompt_frames], dtype=np.int32),
            "embedding": speaker_embedding,
        }
        outputs = self._run_engine("token2wav_flow_frontend", feed, num_outputs=4)
        mu, mask, spks, cond = (torch.from_numpy(value).to(torch.float16) for value in outputs)

        noise = self.flow_noise[:, :, : mu.shape[2]].to(mu.dtype)
        mel = self.run_cfm(mu, mask, spks, cond, noise)
        return mel[:, :, prompt_frames : prompt_frames + output_mel_length].float()

    def run_token2wav_chunked(
        self,
        codes: Sequence[int],
        prompt_tokens: torch.Tensor,
        speaker_embedding: torch.Tensor,
        prompt_mel: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize arbitrary-length codes with a static HiFT window.

        Each window holds up to the compiled capacity; later windows prepend a
        small codec overlap as left context, and the overlap waveform is removed
        before concatenation.
        The overlap supplies recent acoustic context to reduce boundary
        discontinuities.
        """
        if not codes:
            return torch.zeros(1, 0, dtype=torch.float32)

        prompt_count = int(prompt_tokens.shape[1])
        window_capacity = min(
            self.flow_token_capacity - prompt_count,
            self.hift_frame_capacity // FLOW_UP_RATE,
        )
        if window_capacity <= 0:
            raise RuntimeError(
                f"voice prompt uses {prompt_count} tokens, leaving no Token2Wav window"
            )
        overlap = min(TOKEN2WAV_OVERLAP_TOKENS, max(0, window_capacity - 1))
        safe_chunk = window_capacity if len(codes) <= window_capacity else window_capacity - overlap

        generated = list(codes)
        audio_chunks: List[torch.Tensor] = []
        start = 0
        while start < len(generated):
            end = min(start + safe_chunk, len(generated))
            context = min(overlap, start)
            chunk_codes = generated[start - context : end]
            mel = self.run_flow(
                chunk_codes,
                prompt_tokens,
                speaker_embedding,
                prompt_mel,
            )
            waveform = self.run_hift(mel)
            expected_samples = len(chunk_codes) * FLOW_UP_RATE * TOKEN2WAV_HOP_LENGTH
            if waveform.ndim != 2 or waveform.shape[-1] != expected_samples:
                raise RuntimeError(
                    f"Token2Wav window output {tuple(waveform.shape)} does not match "
                    f"{expected_samples} samples"
                )
            trim_samples = context * FLOW_UP_RATE * TOKEN2WAV_HOP_LENGTH
            if trim_samples:
                waveform = waveform[..., trim_samples:]
            audio_chunks.append(waveform)
            logger.debug(
                f"Token2Wav window: codes={start}:{end}, context={context}, "
                f"output_samples={int(waveform.shape[-1])}"
            )
            start = end

        return torch.cat(audio_chunks, dim=-1)

    def run_cfm(
        self,
        mu: torch.Tensor,
        mask: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Conditional flow-matching ODE solve with classifier-free guidance.

        Cosine-scheduled timesteps; each step runs the decoder engine once on a
        batch of 2 (conditional and unconditional halves) and combines them with
        ``cfg_rate``, as the workflow ``run_cfm`` does.
        """
        x = noise
        t_span = torch.linspace(0, 1, CFM_TIMESTEPS + 1, dtype=mu.dtype)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        t = t_span[0].unsqueeze(0)
        dt = t_span[1] - t_span[0]
        mask_in = torch.cat((mask, mask), dim=0)
        mu_in = torch.cat((mu, torch.zeros_like(mu)), dim=0)
        spks_in = torch.cat((spks, torch.zeros_like(spks)), dim=0)
        cond_in = torch.cat((cond, torch.zeros_like(cond)), dim=0)
        for step in range(1, len(t_span)):
            feed = {
                "x": torch.cat((x, x), dim=0),
                "mask": mask_in,
                "mu": mu_in,
                "t": torch.cat((t, t), dim=0),
                "spks": spks_in,
                "cond": cond_in,
            }
            derivative = torch.from_numpy(self._run_engine("token2wav_flow_decoder", feed)[0])
            conditional, unconditional = derivative.to(x.dtype).chunk(2, dim=0)
            x = x + dt * ((1.0 + CFM_CFG_RATE) * conditional - CFM_CFG_RATE * unconditional)
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return x

    def run_hift(self, mel: torch.Tensor) -> torch.Tensor:
        """Mel -> waveform through part1 (F0) + host source/STFT + part2.

        The XH2 target has no STFT operator, so the HiFT vocoder is split around
        the host. Generating the sine source in FP32 there also keeps its phase
        accumulation out of the quantized graph, which removes the tremolo of the
        in-graph source.
        """
        mel_frames = int(mel.shape[2])
        if mel_frames > self.hift_frame_capacity:
            raise RuntimeError(
                f"HiFT mel length {mel_frames} exceeds compiled capacity {self.hift_frame_capacity}"
            )
        speech_feat = torch.nn.functional.pad(mel, (0, self.hift_frame_capacity - mel_frames)).to(
            torch.float16
        )
        f0 = torch.from_numpy(self._run_engine("token2wav_hift_part1", {"speech_feat": speech_feat})[0])
        source = hift_source(f0, self.hift_phase_noise, self.hift_source_noise, *self.hift_source_linear)
        source_stft = hift_stft(
            source,
            n_fft=self.hift_stft_n_fft,
            hop_length=self.hift_stft_hop_length,
            target_device=torch.device("cpu"),
            target_dtype=torch.float16,
        )
        waveform = torch.from_numpy(
            self._run_engine(
                "token2wav_hift_part2", {"speech_feat": speech_feat, "source_stft": source_stft}
            )[0]
        )
        # Trim the statically padded tail back to the real mel length.
        return waveform[:, : mel_frames * TOKEN2WAV_HOP_LENGTH].float()

    def generate_speech(
        self,
        full_sequence: Sequence[int],
        hidden_states: torch.Tensor,
        ref_audio_path: str,
        output_audio_path: str,
    ) -> Dict[str, Any]:
        """Run the full TTS + Token2Wav chain and write the wav."""
        started = time.time()
        # Prepare one voice prompt reused by every synthesis window.
        prompt_tokens, speaker_embedding, prompt_mel = self.prepare_voice_prompt(ref_audio_path)

        tts_bound = self._tts_bound(full_sequence)
        segments = self.split_tts_span(full_sequence, hidden_states, tts_bound)
        codes: List[int] = []
        for segment in segments:
            inputs_embeds, semantic, semantic_mask = self.build_tts_inputs(
                full_sequence, hidden_states, segment
            )
            codes.extend(
                self.generate_audio_codes(inputs_embeds, semantic, semantic_mask, self.args.tts_max_new_tokens)
            )
        if not codes:
            raise RuntimeError("TTS produced no audio codes")
        tts_time = time.time() - started

        token2wav_started = time.time()
        waveform = self.run_token2wav_chunked(
            codes,
            prompt_tokens,
            speaker_embedding,
            prompt_mel,
        )
        token2wav_time = time.time() - token2wav_started

        os.makedirs(os.path.dirname(os.path.abspath(output_audio_path)), exist_ok=True)
        duration, rms = write_wav(output_audio_path, waveform, TOKEN2WAV_SAMPLE_RATE)
        logger.info(f"Audio saved: {output_audio_path} ({duration:.2f}s, rms={rms:.4f})")
        return {
            "audio_path": output_audio_path,
            "speech_token_count": len(codes),
            "tts_segments": len(segments),
            "tts_span": [int(tts_bound[0]), (None if tts_bound[1] is None else int(tts_bound[1]))],
            "mel_frames": int(waveform.shape[-1]) // TOKEN2WAV_HOP_LENGTH,
            "sample_rate": TOKEN2WAV_SAMPLE_RATE,
            "duration_s": round(duration, 3),
            "rms": round(rms, 6),
            "performance": {
                "tts_s": round(tts_time, 6),
                "token2wav_s": round(token2wav_time, 6),
                "speech_codes": len(codes),
                "audio_duration_s": duration,
            },
        }

    # ─────────────────────────────────── public ───────────────────────────── #
    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        max_new_tokens: int = 128,
        use_tts_template: bool = False,
    ) -> Dict[str, Any]:
        """Run the understanding pass; returns the reply plus TTS conditioning.

        ``use_tts_template`` appends ``<|tts_bos|>``, which marks the start of the
        span the TTS stage conditions on and makes the model emit the
        speech-oriented reply. The returned ``hidden_states`` cover the prompt
        followed by one state per decoded token, aligned with ``full_sequence``.
        """
        self.last_stage_times = {}
        started = time.perf_counter()
        inputs = self._preprocess(messages, use_tts_template)
        inputs_embeds = self.build_inputs_embeds(inputs)
        prompt_len = int(inputs_embeds.shape[1])

        prefill_started = time.perf_counter()
        logits, past_length, hidden_states = self.run_text_prefill(
            inputs_embeds, collect_hidden=use_tts_template
        )
        prefill_time = time.perf_counter() - prefill_started
        ttft = time.perf_counter() - started

        decode_started = time.perf_counter()
        token_ids = self.run_text_decode(
            logits,
            past_length,
            max_new_tokens,
            hidden_states=hidden_states if use_tts_template else None,
        )
        decode_time = time.perf_counter() - decode_started
        total_time = time.perf_counter() - started

        return {
            "text": self.decode_text(token_ids),
            "full_sequence": inputs["input_ids"][0].tolist() + list(token_ids),
            "hidden_states": torch.cat(hidden_states, dim=1) if use_tts_template else None,
            "performance": {
                **self.last_stage_times,
                "prefill_s": prefill_time,
                "ttft_s": ttft,
                "decode_s": decode_time,
                "prompt_tokens": prompt_len,
                "output_tokens": len(token_ids),
                "decode_tokens": max(0, len(token_ids) - 1),
                "e2e_s": total_time,
            },
        }


def load_wav(path: Path) -> np.ndarray:
    return load_audio(str(path), SPEECH_TOKENIZER_SAMPLE_RATE).numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    args = get_args()
    logger.info(f"args: {args}")
    from PIL import Image

    mode = EXAMPLES_MODE[args.example_idx]
    data_dir = Path(args.data_dir)
    image_path: Optional[Path] = None
    audio_path: Optional[Path] = None
    # Each entry is the content of one user turn.
    if mode == "omni":
        image_path = Path(args.image) if args.image else data_dir / "cars.jpg"
        audio_path = Path(args.audio) if args.audio else data_dir / "cough.wav"
        question = first_not_none(args.question, "结合图像和音频内容，用一句话简述你看到和听到了什么？")
        user_turns = [[Image.open(image_path).convert("RGB"), load_wav(audio_path), question]]
    elif mode == "conv":
        audio_path = data_dir / "comment0.wav"
        question = "comment0.wav -> comment1.wav"
        user_turns = [[load_wav(audio_path)], [load_wav(data_dir / "comment1.wav")]]
    elif mode == "vlm":
        image_path = Path(args.image) if args.image else data_dir / "2233.jpg"
        question = first_not_none(args.question, "请描述一下这张图片的内容。")
        user_turns = [[Image.open(image_path).convert("RGB"), question]]
    elif mode == "music":
        audio_path = Path(args.audio) if args.audio else data_dir / "music.mp3"
        question = first_not_none(args.question, "描述这首乐曲的风格、节奏、力度和情感表达，并指出使用的乐器。")
        user_turns = [[load_wav(audio_path), question]]
    elif mode == "asr":
        audio_path = data_dir / "asr_zh.wav"
        question = first_not_none(args.question, "请将这段中文语音转换为纯文本。")
        user_turns = [[load_wav(audio_path), question]]
    elif mode == "translate":
        audio_path = data_dir / "asr_en.wav"
        question = first_not_none(args.question, "请听这段英文语音，并将其内容翻译成中文。")
        user_turns = [[load_wav(audio_path), question]]
    elif mode == "llm":
        question = first_not_none(args.question, "请介绍一下存算一体技术。")
        user_turns = [[question]]
    else:
        raise ValueError(f"Unsupported example mode: {mode}")

    # Token2Wav clones --ref_audio, else the input audio (``MiniCPMO.chat`` uses
    # the first audio of the messages).
    voice_audio = args.ref_audio or (str(audio_path) if audio_path else None)
    if args.generate_audio and voice_audio is None:
        raise ValueError(f"{mode} has no input audio; speech output needs --ref_audio")

    pipeline = MiniCPMO45HmmPipeline(args)
    os.makedirs(args.output_dir, exist_ok=True)
    system_message = build_system_message(args)
    messages = [system_message] if system_message is not None else []
    print(f"[Question] {question}")
    turns = []
    for turn, contents in enumerate(user_turns):
        messages.append({"role": "user", "content": contents})
        result = pipeline.chat(messages, args.max_new_tokens, args.generate_audio)
        messages.append({"role": "assistant", "content": [result["text"]]})
        entry: Dict[str, Any] = {"text": result["text"]}
        performance = result["performance"]
        print(f"[Answer {turn}] {result['text']}" if len(user_turns) > 1 else f"[Answer] {result['text']}")
        if args.generate_audio:
            name = f"{mode}_output.wav" if len(user_turns) == 1 else f"{mode}_output_{turn}.wav"
            output_audio = os.path.join(args.output_dir, name)
            if args.output_audio_path and turn == len(user_turns) - 1:
                output_audio = args.output_audio_path
            speech = pipeline.generate_speech(
                result["full_sequence"], result["hidden_states"], voice_audio, output_audio
            )
            print(f"[Result] audio: {speech['audio_path']}")
            performance.update(speech.pop("performance"))
            performance["e2e_s"] += performance["tts_s"] + performance["token2wav_s"]
            entry["speech"] = speech
        entry["performance"] = performance
        print(format_performance_report(performance))
        turns.append(entry)

    with open(os.path.join(args.output_dir, "output.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(entry["text"] for entry in turns) + "\n")
    metadata = {
        "example_idx": args.example_idx,
        "mode": mode,
        "question": question,
        "image": str(image_path) if image_path else None,
        "audio": str(audio_path) if audio_path else None,
        "voice_audio": voice_audio if args.generate_audio else None,
        "tts_requested": bool(args.generate_audio),
        "turns": turns,
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    print(f"[Result] saved to {args.output_dir}")


if __name__ == "__main__":
    main()
