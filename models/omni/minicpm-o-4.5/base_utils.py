#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: base_utils.py
# Description:
#   Shared tcim_lite pipeline base of the MiniCPM-o-4.5 offline and full-duplex demos.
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
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import tcim_lite
import torch
from loguru import logger

from local_processor.processing_minicpmo import MiniCPMOProcessor
from token2wav_frontend import (
    PROMPT_MEL_SAMPLE_RATE,
    SPEECH_TOKENIZER_SAMPLE_RATE,
    load_audio,
    log_mel_spectrogram,
    prepare_flow_prompt,
    prompt_mel_spectrogram,
    speaker_fbank,
    speech_token_length,
)

EXAMPLES_MODE = {
    0: "omni",      # image + audio + text -> text + speech
    1: "conv",      # multi-turn speech conversation -> text + speech
    2: "vlm",       # image + text -> text + speech
    3: "music",     # music audio + text -> text + speech
    4: "asr",       # speech audio -> text (+ speech)
    5: "translate", # English speech audio -> Chinese text (+ speech)
    6: "llm",       # text -> text (+ speech)
}

# Audio pooling: the encoder emits one token per ``audio_pool_step`` CNN frames.
AUDIO_POOL_STEP = 5

# TTS special tokens (config.json tts_config) and HF ``TTSSamplingParams`` defaults.
TTS_AUDIO_BOS_TOKEN_ID = 151687
TTS_NUM_AUDIO_TOKENS = 6562
TTS_EOS_CODE = TTS_NUM_AUDIO_TOKENS - 1
TTS_TEMPERATURE = 0.8
TTS_REPETITION_PENALTY = 1.05
TTS_REPETITION_WINDOW = 16

# Token2Wav: 24 kHz output, 480 waveform samples per mel frame.
TOKEN2WAV_SAMPLE_RATE = PROMPT_MEL_SAMPLE_RATE
TOKEN2WAV_HOP_LENGTH = 480
CFM_TIMESTEPS = 10
CFM_CFG_RATE = 0.7
FLOW_UP_RATE = 2


def fmt_ms(seconds: float, digits: int = 2) -> str:
    return f"{seconds * 1000.0:.{digits}f} ms"


def fmt_tokens_per_s(tokens: int, seconds: float, digits: int = 2) -> str:
    if seconds <= 0:
        return "n/a"
    return f"{tokens / seconds:.{digits}f} tokens/s"


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: tuple) -> np.ndarray:
    """Generate 2D sinusoidal position embeddings for resampler.

    Reproduces the HF Resampler's pos_embed generation (modeling_minicpmo.py
    get_2d_sincos_pos_embed): a [height, width, embed_dim] tensor of sine/cosine
    position encodings over a 2D grid.
    """
    grid_h, grid_w = grid_size
    grid_h_coords = np.arange(grid_h, dtype=np.float32)
    grid_w_coords = np.arange(grid_w, dtype=np.float32)
    grid = np.meshgrid(grid_w_coords, grid_h_coords)  # w goes first
    grid = np.stack(grid, axis=0)  # [2, H, W]

    def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
        """1D sinusoidal embeddings from a 2D position grid."""
        omega = np.arange(embed_dim // 2, dtype=np.float32)
        omega /= embed_dim / 2.0
        omega = 1.0 / 10000 ** omega  # [D/2]
        out = np.einsum("hw,d->hwd", pos, omega)  # [H, W, D/2]
        emb_sin = np.sin(out)
        emb_cos = np.cos(out)
        return np.concatenate([emb_sin, emb_cos], axis=-1)  # [H, W, D]

    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=-1)  # [H, W, embed_dim]


@dataclass(frozen=True)
class EngineRole:
    """One compiled engine and where it belongs.

    ``group`` selects the weight manager (and therefore the device): the LLM pair
    shares device-resident KV cache so it must stay on one device, while the
    multimodal / speech engines can live on another. ``speech`` marks the engines
    only needed when audio generation is requested.
    """

    name: str
    group: str
    speech: bool = False


# Decoder pairs whose prefill/decode engines share device KV cache buffers.
DECODER_PAIRS: Tuple[Tuple[str, str], ...] = (("prefill", "decode"), ("tts_prefill", "tts_decode"))


@dataclass
class DecoderCacheState:
    """KV geometry of one prefill/decode pair, as reported by the compiled engine.

    The compiled ``context_length`` can differ from the HMONNX export, and the
    LLM/TTS device cache is int8 while the ONNX graph declares fp16, so these
    values are always read back from the engine instead of being assumed.
    """

    names: List[str] = field(default_factory=list)
    shape: Tuple[int, ...] = ()
    dtype: Any = np.int8
    context_length: int = 0


def get_input_infos(engine) -> Dict[str, Any]:
    return {
        engine.get_input_name(i): engine.get_input_info(engine.get_input_name(i))
        for i in range(engine.get_num_inputs())
    }


def get_input_names(engine) -> List[str]:
    return [engine.get_input_name(i) for i in range(engine.get_num_inputs())]


def load_embedding(path: str) -> torch.Tensor:
    """Load an exported embedding table as a plain fp16 weight matrix."""
    assert os.path.exists(path), f"{path} not found"
    state = torch.load(path, map_location="cpu", weights_only=True)
    weight = state["weight"] if isinstance(state, dict) else state
    return weight.to(torch.float16)


def _as_numpy(value: Any, dtype: Any) -> np.ndarray:
    """Contiguous numpy view of a torch/numpy value in the engine's dtype."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value).astype(dtype, copy=False))


class MiniCPMO45HmmBase:
    """Engine loading and the stages shared by the offline and streaming pipelines.

    Subclasses set ``ENGINE_ROLES`` and ``CACHE_PAIRS`` and extend
    ``_init_engine_meta`` with their own engine shapes.
    """

    ENGINE_ROLES: Tuple[EngineRole, ...] = ()
    CACHE_PAIRS: Tuple[Tuple[str, str], ...] = DECODER_PAIRS

    def __init__(self, args: argparse.Namespace, skip_roles: Sequence[str] = ()):
        self.args = args
        self.generate_audio = bool(args.generate_audio)
        # Roles whose results the caller already has (e.g. a cached voice prompt).
        self.skip_roles = set(skip_roles)
        self.engines: Dict[str, Any] = {}
        self.input_names: Dict[str, List[str]] = {}
        self.input_infos: Dict[str, Dict[str, Any]] = {}
        self.cache_state: Dict[str, DecoderCacheState] = {}

        logger.info("Loading processor and embeddings...")
        self.processor = MiniCPMOProcessor.from_local(args.model_dir)
        self.tokenizer = self.processor.tokenizer
        # SigLIP position ids index a (image_size / patch_size)^2 table (70x70 for
        # 980/14). It is unrelated to the compiled patch capacity, so it comes
        # from the checkpoint config rather than the engine shape.
        with open(os.path.join(args.model_dir, "config.json"), encoding="utf-8") as handle:
            vision_config = json.load(handle)["vision_config"]
        self.vision_num_patches_per_side = int(vision_config["image_size"]) // int(vision_config["patch_size"])

        hmquant_dir = Path(args.embedding_path)
        self.token_embedding = load_embedding(str(hmquant_dir / "quant_embedding.pt"))
        self.hidden_dims = int(self.token_embedding.shape[-1])
        logger.info(f"  token_embedding: {tuple(self.token_embedding.shape)}")
        if self.generate_audio:
            self.tts_text_embedding = load_embedding(str(hmquant_dir / "tts_text_embedding.pt"))
            self.tts_code_embedding = load_embedding(str(hmquant_dir / "tts_code_embedding.pt"))
            logger.info(
                f"  tts_text_embedding: {tuple(self.tts_text_embedding.shape)}, "
                f"tts_code_embedding: {tuple(self.tts_code_embedding.shape)}"
            )

        self._load_engines()
        self._init_engine_meta()

    # ──────────────────────────── engine loading ──────────────────────────── #
    def _weight_managers(self) -> Dict[str, Any]:
        """Return the weight managers used by the selected device layout.

        A WeightManager owns the device-resident weight pool. The default
        single-device layout deliberately returns the same object for every
        engine group, including the prefill/decode pairs.
        """
        args = self.args
        if args.run_device_num == 1:
            device_manager = tcim_lite.runtime.DevManager([args.device_id], "Xh2HalBackend")
            weight_manager = tcim_lite.runtime.WeightManager(device_manager)
            logger.info(
                f"  All engines -> device {args.device_id}; "
                "prefill/decode and multimodal/speech share one WeightManager"
            )
            return {"llm": weight_manager, "mm": weight_manager, "speech": weight_manager}

        if tcim_lite.runtime.get_device_num() < 2:
            raise RuntimeError("run_device_num=2 requires at least 2 devices")
        llm_manager = tcim_lite.runtime.WeightManager(args.device_id)
        other_device_id = 1 - args.device_id
        other_manager = tcim_lite.runtime.WeightManager(other_device_id)
        logger.info(
            f"  LLM engines -> device {args.device_id}; "
            f"multimodal/speech engines -> device {other_device_id}"
        )
        return {"llm": llm_manager, "mm": other_manager, "speech": other_manager}

    def _load_engines(self) -> None:
        managers = self._weight_managers()
        # Decode engines declare their cache inputs as dummy tensors so loading
        # allocates nothing for them; they are bound to the prefill buffers below.
        dummy_owner = {decode: prefill for prefill, decode in self.CACHE_PAIRS}

        logger.info("Loading HMM engines...")
        for role in self.ENGINE_ROLES:
            if (role.speech and not self.generate_audio) or role.name in self.skip_roles:
                continue
            path = getattr(self.args, f"{role.name}_path")
            started = time.time()
            option = tcim_lite.runtime.Option(managers[role.group])
            if role.name in dummy_owner:
                option.set_dummy_tensors(
                    [name for name in self.input_names[dummy_owner[role.name]] if "cache" in name]
                )
            try:
                engine = tcim_lite.runtime.load(path, option)
            except Exception as exc:
                raise RuntimeError(f"Failed to load HMM ({role.name}): {path}") from exc
            self.engines[role.name] = engine
            self.input_names[role.name] = get_input_names(engine)
            self.input_infos[role.name] = get_input_infos(engine)
            logger.info(f"  Loaded [{role.name}] in {time.time() - started:.1f}s: {path}")

        for prefill_name, decode_name in self.CACHE_PAIRS:
            if decode_name not in self.engines:
                continue
            self.cache_state[prefill_name] = self._read_cache_state(prefill_name)
            self._bind_cache(prefill_name, decode_name)
        logger.info("All HMM engines loaded.")

    def _read_cache_state(self, prefill_name: str) -> DecoderCacheState:
        """Read the KV geometry of a decoder pair from the compiled engine."""
        infos = self.input_infos[prefill_name]
        names = [name for name in self.input_names[prefill_name] if "cache" in name]
        if not names:
            raise RuntimeError(f"{prefill_name} engine exposes no KV cache inputs")
        info = infos[names[0]]
        shape = tuple(int(dim) for dim in info.shape)
        return DecoderCacheState(
            names=names,
            shape=shape,
            dtype=np.dtype(info.dtype),
            # Cache layout is [batch, heads, context_length, head_dim].
            context_length=int(shape[2]),
        )

    def _bind_cache(self, prefill_name: str, decode_name: str) -> None:
        """Point the decode engine's cache inputs at the prefill device buffers.

        After this both engines address the same device memory, so decode picks up
        exactly what prefill wrote and neither side copies a cache through the
        host. ``set_input`` on a cache input replaces the binding, so this has to
        run again after any reset.
        """
        prefill_engine = self.engines[prefill_name]
        decode_engine = self.engines[decode_name]
        prefill_names = set(self.input_names[prefill_name])
        for name in self.input_names[decode_name]:
            if "cache" in name and name in prefill_names:
                decode_engine.set_input(name, prefill_engine.get_dev_input(name))

    def _reset_decoder_cache(self, prefill_name: str) -> None:
        """Zero a decoder pair's KV cache, then restore the prefill->decode binding.

        Required before every generation: the device buffers are uninitialized at
        process start and keep the previous turn's state afterwards, so without
        this the attention reads stale memory and results vary between runs.
        """
        state = self.cache_state[prefill_name]
        engine = self.engines[prefill_name]
        zeros = np.zeros(state.shape, dtype=state.dtype)
        for name in state.names:
            engine.set_input(name, zeros)
        decode_name = next(dec for pre, dec in self.CACHE_PAIRS if pre == prefill_name)
        self._bind_cache(prefill_name, decode_name)

    # ───────────────────────────── engine metadata ────────────────────────── #
    def _init_engine_meta(self) -> None:
        """Read the shapes both pipelines use from the loaded engines.

        The compiled engines are the source of truth: the LLM/TTS context lengths
        can differ from the HMONNX export and the device cache dtype is int8, so
        nothing here is taken from config.yaml or the ONNX metadata.
        """
        self.prefill_chunk = int(self.input_infos["prefill"]["input_1"].shape[1])
        self.llm_context_length = self.cache_state["prefill"].context_length

        visual_infos = self.input_infos["visual"]
        self.vision_patch_size = int(visual_infos["pixel_values"].shape[2])
        self.vision_max_patches = int(visual_infos["position_ids"].shape[1])
        self.vision_embed_dim = int(visual_infos["resampler_pos_embed"].shape[-1])

        if not self.generate_audio:
            return

        tts_infos = self.input_infos["tts_prefill"]
        self.tts_prefill_chunk = int(tts_infos["input_1"].shape[1])
        self.tts_semantic_size = int(tts_infos["semantic_hidden_states"].shape[-1])
        self.tts_context_length = self.cache_state["tts_prefill"].context_length
        # The TTS attention mask spans the compiled cache capacity, which may be
        # larger than the HMONNX export's (4096 vs 2048).
        self.tts_mask_length = int(tts_infos["attention_mask"].shape[-1])

        # The duplex demo skips the voice-prompt engines when it loads a cached voice.
        if "speaker" in self.engines:
            speaker_infos = self.input_infos["speaker"]
            # Compiled graphs name the campplus fbank input `fbank_features`; older
            # exports used the generic ONNX name `input`.
            self.speaker_input_name = next(
                (name for name in ("fbank_features", "input") if name in speaker_infos),
                next(iter(speaker_infos)),
            )
            self.campplus_seq_len = int(speaker_infos[self.speaker_input_name].shape[1])
            tokenizer_infos = self.input_infos["speech2tokenizer"]
            self.speech_tokenizer_frames = int(tokenizer_infos["feats"].shape[-1])
            self.speech_tokenizer_mels = int(tokenizer_infos["feats"].shape[1])

        part2 = self.engines["token2wav_hift_part2"]
        part2_infos = self.input_infos["token2wav_hift_part2"]
        self.hift_frame_capacity = int(self.input_infos["token2wav_hift_part1"]["speech_feat"].shape[-1])
        # ``source_stft`` is [real; imag] over n_fft // 2 + 1 bins and spans the
        # part2 waveform, so the STFT size and hop follow from the part2 graph.
        stft_bins = int(part2_infos["source_stft"].shape[1]) // 2
        self.hift_stft_n_fft = (stft_bins - 1) * 2
        source_frames = int(part2_infos["source_stft"].shape[-1])
        waveform_length = int(part2.get_output_info(part2.get_output_name(0)).shape[-1])
        self.hift_stft_hop_length = waveform_length // (source_frames - 1)

    # ───────────────────────────── engine execution ───────────────────────── #
    def _run_engine(self, role: str, feed: Dict[str, Any], num_outputs: int = 1) -> List[np.ndarray]:
        """Set inputs, run one engine synchronously and fetch its outputs."""
        engine = self.engines[role]
        infos = self.input_infos[role]
        for name, value in feed.items():
            engine.set_input(name, _as_numpy(value, np.dtype(infos[name].dtype)))
        engine.run()
        engine.sync()
        return [
            engine.get_output(engine.get_output_name(index)).numpy().copy() for index in range(num_outputs)
        ]

    # ────────────────────────────── visual stage ──────────────────────────── #
    def _prepare_vision_inputs(
        self, pixel_values: Sequence[torch.Tensor], target_sizes: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad the per-slice patch sequences into the static ViT layout.

        Reproduces the exporter's ``XHMiniCPMOVisionModel.prepare_inputs``: each
        slice is ``[3 * patch_size, num_patches * patch_size]`` as flattened by the
        processor, zero-padded to ``max_patches``, reshaped to
        ``[1, 3, patch_size, max_patches * patch_size]``, and paired with bucketed
        2D position ids plus an additive mask over the valid patches.

        Also generates 2D sinusoidal position embeddings for the resampler, matching
        the grid size of each image slice.
        """
        patch_size = self.vision_patch_size
        max_patches = self.vision_max_patches
        max_length = max_patches * patch_size

        flattened = []
        for image in pixel_values:
            values = image.flatten(end_dim=1).permute(1, 0)
            padded = torch.zeros(max_length, values.shape[1], dtype=values.dtype)
            padded[: values.shape[0]] = values
            flattened.append(padded)
        pixels = torch.stack(flattened, dim=0)
        batch = pixels.shape[0]
        pixels = pixels.permute(0, 2, 1).reshape(batch, 3, patch_size, max_length)

        sizes = target_sizes.reshape(-1, 2).to(torch.int32)
        patch_mask = torch.zeros((batch, max_patches), dtype=torch.bool)
        for index in range(batch):
            patch_mask[index, : int(sizes[index, 0]) * int(sizes[index, 1])] = True

        attention_mask = 1.0 - patch_mask[:, None, None, :].expand(
            batch, 1, max_patches, max_patches
        ).to(torch.float16)
        attention_mask = attention_mask.masked_fill(
            attention_mask.to(torch.bool), torch.finfo(torch.float16).min
        )

        num_per_side = self.vision_num_patches_per_side
        boundaries = torch.arange(1 / num_per_side, 1.0, 1 / num_per_side)
        position_ids = torch.zeros((batch, max_patches), dtype=torch.int64)
        for index in range(batch):
            height, width = int(sizes[index, 0]), int(sizes[index, 1])
            height_coords = torch.arange(0, 1 - 1e-6, 1 / height)
            width_coords = torch.arange(0, 1 - 1e-6, 1 / width)
            positions = (
                torch.bucketize(height_coords, boundaries, right=True)[:, None] * num_per_side
                + torch.bucketize(width_coords, boundaries, right=True)
            ).flatten()
            position_ids[index, patch_mask[index]] = positions

        # Generate 2D sinusoidal position embeddings for resampler
        resampler_pos_embeds = []
        for index in range(batch):
            height, width = int(sizes[index, 0]), int(sizes[index, 1])
            pos_embed = get_2d_sincos_pos_embed(self.vision_embed_dim, (height, width))
            resampler_pos_embeds.append(torch.from_numpy(pos_embed).float())
        # Stack and pad to max_patches
        resampler_pos_embed = torch.zeros((batch, max_patches, self.vision_embed_dim), dtype=torch.float32)
        for index in range(batch):
            num_patches = resampler_pos_embeds[index].shape[0] * resampler_pos_embeds[index].shape[1]
            resampler_pos_embed[index, :num_patches] = resampler_pos_embeds[index].reshape(num_patches, -1)

        resampler_key_padding_mask = torch.zeros((batch, max_patches), dtype=torch.float16)
        resampler_key_padding_mask.masked_fill_(~patch_mask, torch.finfo(torch.float16).min)
        return (
            pixels, position_ids, attention_mask,
            resampler_pos_embed.permute(1, 0, 2).contiguous(), resampler_key_padding_mask,
        )

    def run_visual(
        self, pixel_values: Sequence[torch.Tensor], target_sizes: torch.Tensor
    ) -> torch.Tensor:
        """Encode every image slice, one engine call per slice (static batch 1)."""
        pixels, position_ids, attention_mask, resampler_pos_embed, key_padding_mask = self._prepare_vision_inputs(
            pixel_values, target_sizes
        )
        outputs = []
        for index in range(pixels.shape[0]):
            feed = {
                "pixel_values": pixels[index : index + 1],
                "position_ids": position_ids[index : index + 1],
                "attention_mask": attention_mask[index : index + 1],
                "resampler_pos_embed": resampler_pos_embed[:, index : index + 1],
                "resampler_key_padding_mask": key_padding_mask[index : index + 1],
            }
            outputs.append(torch.from_numpy(self._run_engine("visual", feed)[0]))
        # [num_slices, num_image_tokens, hidden]
        return torch.cat(outputs, dim=0)

    # ───────────────────────────── TTS / Token2Wav ────────────────────────── #
    def _tts_attention_mask(self, past_length: int, current_length: int, chunk: int) -> torch.Tensor:
        """Causal mask over the compiled cache capacity."""
        mask = torch.full(
            (1, 1, chunk, self.tts_mask_length), torch.finfo(torch.float16).min, dtype=torch.float16
        )
        for row in range(current_length):
            mask[:, :, row, : past_length + row + 1] = 0
        return mask

    def prepare_voice_prompt(
        self, ref_audio_path: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Derive the Token2Wav prompt from the reference wav.

        Returns ``(prompt_tokens, speaker_embedding, prompt_mel)``, reproducing
        ``Token2wav._prepare_prompt``: the 16 kHz log-mel is quantized by the
        speech-tokenizer engine, the mean-normalized fbank gives the campplus
        speaker embedding, and the 24 kHz CosyVoice mel is the flow prompt.
        """
        audio_16k = load_audio(ref_audio_path, SPEECH_TOKENIZER_SAMPLE_RATE)

        mel = log_mel_spectrogram(audio_16k, n_mels=self.speech_tokenizer_mels)
        frames = int(mel.shape[-1])
        if frames > self.speech_tokenizer_frames:
            logger.warning(
                f"reference audio has {frames} mel frames, truncating to the compiled "
                f"{self.speech_tokenizer_frames}"
            )
            mel = mel[..., : self.speech_tokenizer_frames]
            frames = self.speech_tokenizer_frames
        feed = {
            "feats": torch.nn.functional.pad(
                mel, (0, self.speech_tokenizer_frames - frames)
            ).unsqueeze(0),
            # The engine is compiled at full capacity, so it always receives it.
            "feats_length": np.array([self.speech_tokenizer_frames], dtype=np.int32),
        }
        tokens = torch.from_numpy(self._run_engine("speech2tokenizer", feed)[0])
        prompt_tokens = tokens.reshape(1, -1)[:, : speech_token_length(frames)].to(torch.int32)

        fbank = speaker_fbank(audio_16k)
        if fbank.shape[0] > self.campplus_seq_len:
            fbank = fbank[: self.campplus_seq_len]
        elif fbank.shape[0] < self.campplus_seq_len:
            fbank = torch.nn.functional.pad(fbank, (0, 0, 0, self.campplus_seq_len - fbank.shape[0]))
        speaker_embedding = torch.from_numpy(
            self._run_engine("speaker", {self.speaker_input_name: fbank.unsqueeze(0)})[0]
        ).reshape(1, -1)

        audio_24k = load_audio(ref_audio_path, PROMPT_MEL_SAMPLE_RATE)
        prompt_mel = prompt_mel_spectrogram(audio_24k).transpose(1, 2)  # [1, frames, 80]
        prompt_mel = prepare_flow_prompt(prompt_tokens, prompt_mel, FLOW_UP_RATE)
        logger.info(
            f"Voice prompt: {int(prompt_tokens.shape[1])} tokens, "
            f"{int(prompt_mel.shape[1])} prompt mel frames"
        )
        return prompt_tokens, speaker_embedding, prompt_mel
