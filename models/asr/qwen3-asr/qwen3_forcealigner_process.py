# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_forcealigner_process.py
# Description:
#   CPU-side Qwen3 ForceAligner preparation, embedding fusion, and output parsing.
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

"""CPU-side processing for the model-local Qwen3 ForceAligner stages."""

from pathlib import Path

import numpy as np

from postmo_engine.core import PostMoProcessor, UnsupportedFeatureError
from qwen3_forcealigner_types import (
    Qwen3ForceAlignedWord,
    Qwen3ForceAlignEncodeInputs,
    Qwen3ForceAlignEncodeOutputs,
    Qwen3ForceAlignPrefillInputs,
    Qwen3ForceAlignPrefillOutputs,
    Qwen3ForceAlignPreparedRequest,
    Qwen3ForceAlignRequest,
)

AUDIO_PAD_TOKEN = "<|audio_pad|>"
SAMPLE_RATE = 16000


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class Qwen3ForceAlignProcess(PostMoProcessor):
    def __init__(
        self,
        processor_path,
        embedding_path,
        embedding_size: int,
        encode_feature_length: int,
        prefill_length: int,
        perf=None,
    ):
        if embedding_size <= 0 or encode_feature_length <= 0 or prefill_length <= 0:
            raise ValueError(
                "embedding_size, encode_feature_length, and prefill_length must be positive"
            )
        from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
        from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForceAlignProcessor
        from transformers import AutoConfig

        self.processor = Qwen3ASRProcessor.from_pretrained(
            processor_path, fix_mistral_regex=True
        )
        self.tokenizer = self.processor.tokenizer
        self.config = AutoConfig.from_pretrained(
            processor_path, trust_remote_code=True
        )
        if int(self.config.thinker_config.text_config.hidden_size) != embedding_size:
            raise ValueError("processor hidden size does not match embedding_size")
        self.aligner_processor = Qwen3ForceAlignProcessor()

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
        self.prefill_length = prefill_length
        self.perf = perf
        vocab = self.tokenizer.get_vocab()
        self.audio_pad_id = (
            self.tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
            if AUDIO_PAD_TOKEN in vocab
            else self.tokenizer.encode(AUDIO_PAD_TOKEN, add_special_tokens=False)[0]
        )

    @staticmethod
    def _load_audio(audio) -> np.ndarray:
        if isinstance(audio, np.ndarray):
            audio_array = np.asarray(audio, dtype=np.float32).reshape(-1)
        else:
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
            if sample_rate != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(
                    waveform, orig_freq=sample_rate, new_freq=SAMPLE_RATE
                )
            audio_array = _as_numpy(waveform).astype(np.float32, copy=False)

        if audio_array.size == 0:
            raise ValueError("audio must not be empty")
        peak = float(np.max(np.abs(audio_array)))
        if peak > 1.0:
            audio_array = audio_array / peak
        return np.ascontiguousarray(audio_array, dtype=np.float32)

    def preprocess(
        self, request: Qwen3ForceAlignRequest
    ) -> Qwen3ForceAlignPreparedRequest:
        if not isinstance(request, Qwen3ForceAlignRequest):
            raise TypeError("request must be a Qwen3ForceAlignRequest")
        audio = self._load_audio(request.audio)
        words, aligner_text = self.aligner_processor.encode_timestamp(
            request.text, request.language
        )
        inputs = self.processor(
            text=[aligner_text], audio=[audio], return_tensors="pt", padding=True
        )
        features = _as_numpy(inputs["input_features"])
        input_ids = _as_numpy(inputs["input_ids"]).astype(np.int64, copy=False)
        attention_mask = _as_numpy(inputs["feature_attention_mask"])
        if features.ndim != 3 or features.shape[0] != 1 or features.shape[2] == 0:
            raise ValueError("processor must produce non-empty batch-1 audio features")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("processor must produce a non-empty batch-1 token sequence")
        if attention_mask.ndim != 2 or attention_mask.shape[0] != 1:
            raise ValueError("processor must produce a batch-1 feature attention mask")
        feature_length = int(attention_mask.sum(axis=-1)[0])
        if not 0 < feature_length <= features.shape[2]:
            raise ValueError("feature attention mask produced an invalid feature length")
        if feature_length > self.encode_feature_length:
            raise ValueError("audio features exceed encode_feature_length capacity")
        return Qwen3ForceAlignPreparedRequest(
            input_ids=np.ascontiguousarray(input_ids),
            features=np.array(
                features[:, :, :feature_length], dtype=np.float32, order="C", copy=True
            ),
            feature_length=feature_length,
            words=tuple(words),
            audio_length_s=audio.size / SAMPLE_RATE,
        )

    def build_encode_inputs(
        self, prepared: Qwen3ForceAlignPreparedRequest
    ) -> Qwen3ForceAlignEncodeInputs:
        features = np.asarray(prepared.features, dtype=np.float32)
        if (
            features.ndim != 3
            or features.shape[0] != 1
            or not 0 < prepared.feature_length <= self.encode_feature_length
            or features.shape[2] != prepared.feature_length
        ):
            raise ValueError(
                "encode features must be unpadded [1, mel, feature_length] within capacity"
            )
        return Qwen3ForceAlignEncodeInputs(
            np.ascontiguousarray(features), prepared.feature_length
        )

    @staticmethod
    def audio_output_length(input_length: int) -> int:
        remainder = input_length % 100
        feature_length = (remainder - 1) // 2 + 1
        return int(
            ((feature_length - 1) // 2 + 1 - 1) // 2
            + 1
            + (input_length // 100) * 13
        )

    def merge_encode(
        self,
        prepared: Qwen3ForceAlignPreparedRequest,
        outputs: Qwen3ForceAlignEncodeOutputs,
    ) -> Qwen3ForceAlignPrefillInputs:
        if outputs.feature_length != prepared.feature_length:
            raise ValueError("encode output feature_length does not match the request")
        output_length = self.audio_output_length(outputs.feature_length)
        audio_embeds = _as_numpy(outputs.embeddings)
        if audio_embeds.ndim == 2:
            audio_embeds = audio_embeds[None, :, :]
        if (
            audio_embeds.ndim != 3
            or audio_embeds.shape[0] != 1
            or audio_embeds.shape[2] != self.embedding_size
            or audio_embeds.shape[1] < output_length
        ):
            raise ValueError("encode embeddings do not contain the valid audio output")
        audio_embeds = audio_embeds[:, :output_length, :]

        input_ids = np.asarray(prepared.input_ids, dtype=np.int64)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("input_ids must be a batch-1 token sequence")
        if np.any(input_ids < 0) or np.any(input_ids >= self.embedding_weight.shape[0]):
            raise ValueError("input token ID is outside the embedding vocabulary")
        pad_indices = np.flatnonzero(input_ids[0] == self.audio_pad_id)
        if pad_indices.size == 0 or np.any(np.diff(pad_indices) != 1):
            raise ValueError("processor input must contain one contiguous audio pad span")
        if pad_indices.size != output_length:
            raise ValueError("audio pad span does not match the valid audio embedding length")

        text_embeds = self.embedding_weight[input_ids]
        fused = np.concatenate(
            (
                text_embeds[:, : pad_indices[0], :],
                audio_embeds,
                text_embeds[:, pad_indices[-1] + 1 :, :],
            ),
            axis=1,
        )
        input_length = int(fused.shape[1])
        if input_length > self.prefill_length:
            raise ValueError("fused input exceeds prefill_length capacity")
        return Qwen3ForceAlignPrefillInputs(
            embeddings=np.ascontiguousarray(fused, dtype=np.float16),
            input_ids=np.ascontiguousarray(input_ids),
            input_length=input_length,
        )

    def build_prefill_inputs(
        self, prepared: Qwen3ForceAlignPrefillInputs
    ) -> Qwen3ForceAlignPrefillInputs:
        return prepared

    def postprocess(
        self,
        prepared: Qwen3ForceAlignPreparedRequest,
        outputs: Qwen3ForceAlignPrefillOutputs,
    ) -> tuple[Qwen3ForceAlignedWord, ...]:
        logits = _as_numpy(outputs.logits)
        input_ids = np.asarray(outputs.input_ids, dtype=np.int64)
        if logits.ndim == 2:
            logits = logits[None, :, :]
        if logits.ndim != 3 or logits.shape[0] != 1:
            raise ValueError("prefill logits must have shape [1, sequence, vocabulary]")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("prefill input_ids must be a batch-1 token sequence")
        input_length = input_ids.shape[1]
        if logits.shape[1] < input_length:
            raise ValueError("prefill logits sequence is shorter than input_length")
        output_ids = np.argmax(logits[:, :input_length, :], axis=-1)
        timestamp_ids = output_ids[input_ids == int(self.config.timestamp_token_id)]
        timestamp_ms = timestamp_ids * self.config.timestamp_segment_time
        parsed = self.aligner_processor.parse_timestamp(
            list(prepared.words), timestamp_ms
        )
        return tuple(
            Qwen3ForceAlignedWord(
                text=item["text"],
                start_time=round(item["start_time"] / 1000.0, 3),
                end_time=round(item["end_time"] / 1000.0, 3),
            )
            for item in parsed
        )

    def build_decode_inputs(self, token_id: int):
        raise UnsupportedFeatureError("Qwen3 ForceAligner does not support decode")

    def sample_prefill_outputs(self, outputs: Qwen3ForceAlignPrefillOutputs, context):
        raise UnsupportedFeatureError(
            "use postprocess(prepared, outputs) for Qwen3 ForceAligner"
        )

    def sample_decode_outputs(self, outputs, context):
        raise UnsupportedFeatureError("Qwen3 ForceAligner does not support decode")

    def decode_text(
        self,
        token_ids: tuple[int, ...],
        emitted_text: str,
        *,
        final: bool = False,
    ) -> str:
        raise UnsupportedFeatureError("Qwen3 ForceAligner does not support text decode")
