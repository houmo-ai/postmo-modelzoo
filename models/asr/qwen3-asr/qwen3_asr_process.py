# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_asr_process.py
# Description:
#   CPU-side Qwen3-ASR audio preparation and text processing.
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

"""CPU-side Qwen3-ASR audio preparation and text processing."""

from pathlib import Path
import re

import numpy as np

from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    PostMoProcessor,
    PrefillInputs,
    PrefillOutputs,
)
from postmo_engine.sampling import SamplingContext, TokenSampler
from qwen3_asr_types import (
    Qwen3AsrEncodeInputs,
    Qwen3AsrEncodeOutputs,
    Qwen3AsrFeatureChunk,
    Qwen3AsrPreparedRequest,
)

AUDIO_PAD_TOKEN = "<|audio_pad|>"
ASR_TEXT_PATTERN = re.compile(r"(?<=<asr_text>)[\s\S]*")
PUNCTUATION_CHARS = set(
    "\uff0c\u3002\uff01\uff1f\uff1b\uff1a''\uff08\uff09\u3010\u3011"
    "\u300a\u300b\u3001\u00b7\u2026\u2014,.!?;:\"'()[]<>- "
)


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def is_valid_char(codepoint: int) -> bool:
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0x2A700 <= codepoint <= 0x2B73F
        or 0x2B740 <= codepoint <= 0x2B81F
        or 0x2B820 <= codepoint <= 0x2CEAF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x2F800 <= codepoint <= 0x2FA1F
        or 0x0041 <= codepoint <= 0x005A
        or 0x0061 <= codepoint <= 0x007A
        or 0x0030 <= codepoint <= 0x0039
        or chr(codepoint) in PUNCTUATION_CHARS
    )


def filter_valid_chars(text: str) -> str:
    return "".join(character for character in text if is_valid_char(ord(character)))


def extract_asr_text(text: str) -> str:
    match = ASR_TEXT_PATTERN.search(text)
    return match.group() if match else text


class Qwen3AsrProcess(PostMoProcessor):
    def __init__(
        self,
        processor_path,
        embedding_path,
        embedding_size: int,
        encode_feature_length: int,
        *,
        perf=None,
        sampler: TokenSampler | None = None,
    ):
        if embedding_size <= 0 or encode_feature_length <= 0:
            raise ValueError("embedding_size and encode_feature_length must be positive")
        from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
        from transformers import AutoConfig

        self.processor = Qwen3ASRProcessor.from_pretrained(
            processor_path, fix_mistral_regex=True
        )
        self.tokenizer = self.processor.tokenizer
        config = AutoConfig.from_pretrained(processor_path, trust_remote_code=True)
        if int(config.thinker_config.text_config.hidden_size) != embedding_size:
            raise ValueError("processor hidden size does not match embedding_size")
        if Path(embedding_path).suffix == ".npy":
            weight = np.load(embedding_path, allow_pickle=False)
        else:
            import torch

            weight = torch.load(embedding_path, map_location="cpu", weights_only=False)
            if isinstance(weight, dict):
                weight = weight["weight"]
            elif hasattr(weight, "weight"):
                weight = weight.weight
            weight = weight.to(torch.float16)
        weight = _as_numpy(weight)
        if weight.ndim == 1:
            weight = weight.reshape(-1, embedding_size)
        if weight.ndim != 2 or weight.shape[1] != embedding_size:
            raise ValueError("embedding must have shape (vocab, embedding_size)")
        self.embedding_weight = np.ascontiguousarray(weight, dtype=np.float16)
        self.embedding_size = embedding_size
        self.encode_feature_length = encode_feature_length
        self.perf = perf
        self.sampler = sampler or TokenSampler()
        vocab = self.tokenizer.get_vocab()
        self.audio_pad_id = (
            self.tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
            if AUDIO_PAD_TOKEN in vocab
            else self.tokenizer.encode(AUDIO_PAD_TOKEN, add_special_tokens=False)[0]
        )
        eos = self.tokenizer.eos_token_id
        eos = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        self._eos_token_ids = frozenset(int(token) for token in eos if token is not None)

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._eos_token_ids

    @staticmethod
    def _load_audio(audio) -> np.ndarray:
        if isinstance(audio, np.ndarray):
            # Array input follows the legacy contract: already sampled at 16 kHz.
            return np.asarray(audio, dtype=np.float32).reshape(-1)
        import torchaudio

        load_audio = getattr(torchaudio, "load_with_torchcodec", None)
        if load_audio is None:
            waveform, sample_rate = torchaudio.load(str(audio))
        else:
            try:
                waveform, sample_rate = load_audio(str(audio))
            except ImportError as error:
                raise RuntimeError(
                    "TorchAudio requires torchcodec to decode audio files; "
                    "install the version declared in requirements.txt"
                ) from error
        waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sample_rate, new_freq=16000
            )
        return _as_numpy(waveform).astype(np.float32, copy=False)

    def preprocess(self, audio, system_prompt=None) -> Qwen3AsrPreparedRequest:
        audio_array = self._load_audio(audio)
        if audio_array.size == 0:
            raise ValueError("audio must not be empty")
        system_prompt = "You are a helpful assistant." if system_prompt is None else system_prompt
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role": "user",
            "content": [{"type": "audio", "audio": "placeholder"}],
        })
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        # Extract once from the whole waveform, not separately at chunk edges.
        inputs = self.processor(
            text=prompt, audio=audio_array, return_tensors="pt", padding=True
        )
        features = _as_numpy(inputs["input_features"])
        ids = _as_numpy(inputs["input_ids"]).astype(np.int64, copy=False)
        if features.ndim != 3 or features.shape[0] != 1 or features.shape[2] == 0:
            raise ValueError("processor must produce non-empty batch-1 audio features")
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("processor must produce a non-empty batch-1 token sequence")
        chunks = tuple(
            Qwen3AsrFeatureChunk(
                input_features=np.array(
                    features[:, :, start:start + self.encode_feature_length],
                    dtype=np.float32, order="C", copy=True,
                ),
                feature_length=min(self.encode_feature_length, features.shape[2] - start),
                chunk_index=index,
            )
            for index, start in enumerate(range(0, features.shape[2], self.encode_feature_length))
        )
        return Qwen3AsrPreparedRequest(ids.copy(), chunks, audio_array.size / 16000)

    def build_encode_inputs(self, chunk: Qwen3AsrFeatureChunk) -> Qwen3AsrEncodeInputs:
        features = np.asarray(chunk.input_features, dtype=np.float32)
        if (
            features.ndim != 3 or features.shape[0] != 1
            or not 0 < chunk.feature_length <= self.encode_feature_length
            or features.shape[2] != chunk.feature_length
        ):
            raise ValueError("encode features must be unpadded [1, mel, feature_length] within capacity")
        return Qwen3AsrEncodeInputs(
            np.ascontiguousarray(features), chunk.feature_length, chunk.chunk_index
        )

    @staticmethod
    def audio_output_length(input_length: int) -> int:
        remainder = input_length % 100
        feature_length = (remainder - 1) // 2 + 1
        return int(((feature_length - 1) // 2 + 1 - 1) // 2 + 1 + (input_length // 100) * 13)

    def merge_encode(
        self, prepared: Qwen3AsrPreparedRequest, outputs: Qwen3AsrEncodeOutputs
    ) -> PrefillInputs:
        """Build the complete logical prompt for one independently encoded chunk."""
        if not 0 <= outputs.chunk_index < len(prepared.feature_chunks):
            raise ValueError("encode output chunk_index is outside the prepared request")
        chunk = prepared.feature_chunks[outputs.chunk_index]
        if outputs.feature_length != chunk.feature_length:
            raise ValueError("encode output feature_length does not match the input chunk")
        output_length = self.audio_output_length(outputs.feature_length)
        audio_embeds = _as_numpy(outputs.embeddings)
        if audio_embeds.ndim == 2:
            audio_embeds = audio_embeds[None, :, :]
        if (
            audio_embeds.ndim != 3 or audio_embeds.shape[0] != 1
            or audio_embeds.shape[2] != self.embedding_size
            or audio_embeds.shape[1] < output_length
        ):
            raise ValueError("encode embeddings do not contain the valid batch-1 audio output")
        ids = prepared.input_ids
        if np.any(ids < 0) or np.any(ids >= self.embedding_weight.shape[0]):
            raise ValueError("input token ID is outside the embedding vocabulary")
        pad_indices = np.flatnonzero(ids[0] == self.audio_pad_id)
        if pad_indices.size == 0 or np.any(np.diff(pad_indices) != 1):
            raise ValueError("processor input must contain one contiguous audio pad span")
        text_embeds = self.embedding_weight[ids]
        fused = np.concatenate((
            text_embeds[:, :pad_indices[0], :],
            audio_embeds[:, :output_length, :],
            text_embeds[:, pad_indices[-1] + 1:, :],
        ), axis=1)
        return PrefillInputs(np.ascontiguousarray(fused, dtype=np.float16), int(fused.shape[1]))

    def build_prefill_inputs(self, prepared: PrefillInputs) -> PrefillInputs:
        return prepared

    def build_decode_inputs(self, token_id: int) -> DecodeInputs:
        if not 0 <= token_id < self.embedding_weight.shape[0]:
            raise ValueError("token_id is outside the embedding vocabulary")
        return DecodeInputs(self.embedding_weight[token_id:token_id + 1].reshape(1, 1, -1))

    def sample_prefill_outputs(
        self,
        outputs: PrefillOutputs,
        context: SamplingContext,
    ):
        return self.sampler.sample(outputs.logits, context)

    def sample_decode_outputs(
        self,
        outputs: DecodeOutputs,
        context: SamplingContext,
    ):
        return self.sampler.sample(outputs.logits, context)

    def decode_text(
        self, token_ids: tuple[int, ...], emitted_text: str, final: bool = False
    ) -> str:
        if not final and len(token_ids) <= 10:
            return ""
        stable_ids = token_ids if final else token_ids[:-10]
        text = self.tokenizer.decode(list(stable_ids), skip_special_tokens=True)
        if final:
            text = filter_valid_chars(extract_asr_text(text))
        else:
            match = ASR_TEXT_PATTERN.search(text)
            if not match:
                return ""
            text = filter_valid_chars(match.group())
        return text[len(emitted_text):]
