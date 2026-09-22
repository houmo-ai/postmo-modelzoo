# Copyright (c) 2026 HOUMO AI
#
# File: moss_transcribe_diarize_process.py
# Description:
#   CPU-side MOSS-Transcribe-Diarize audio preparation and text processing.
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

"""CPU-side MOSS-Transcribe-Diarize audio preparation and text processing."""

from pathlib import Path

import numpy as np

from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    PostMoProcessor,
    PrefillInputs,
    PrefillOutputs,
)
from postmo_engine.sampling import SamplingContext, TokenSampler
from moss_transcribe_diarize_types import (
    MossTranscribeDiarizeEncodeInputs,
    MossTranscribeDiarizeEncodeOutputs,
    MossTranscribeDiarizeFeatureChunk,
    MossTranscribeDiarizePreparedRequest,
)

AUDIO_PAD_TOKEN = "<|audio_pad|>"
SAMPLING_RATE = 16000
WHISPER_ENCODER_STRIDE = 2
AUDIO_MERGE_SIZE = 4
DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _load_state_tensor(path: str | Path) -> np.ndarray:
    suffix = Path(path).suffix
    if suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        if "projection.weight" in state:
            state = state["projection.weight"]
        elif "weight" in state:
            state = state["weight"]
        elif "lm_head" in state:
            nested = state["lm_head"]
            if isinstance(nested, dict) and "weight" in nested:
                state = nested["weight"]
            elif hasattr(nested, "weight"):
                state = nested.weight
            else:
                state = nested
        else:
            raise KeyError(f"unsupported weight dict keys in {path}: {list(state.keys())[:8]}")
    elif hasattr(state, "weight"):
        state = state.weight
    return _as_numpy(state)


def _load_waveform(path: str):
    import warnings
    import torchaudio

    load_audio = getattr(torchaudio, "load_with_torchcodec", None)
    if load_audio is not None:
        try:
            return load_audio(path)
        except (ImportError, OSError, RuntimeError):
            pass
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*load_with_torchcodec.*")
        warnings.filterwarnings(
            "ignore", message=r".*StreamingMediaDecoder has been deprecated.*"
        )
        return torchaudio.load(path)


def audio_token_length(num_samples: int, hop_length: int, merge_size: int) -> int:
    stride = int(hop_length) * WHISPER_ENCODER_STRIDE * int(merge_size)
    return (int(num_samples) - 1) // stride + 1


class MossTranscribeDiarizeProcess(PostMoProcessor):
    def __init__(
        self,
        processor_path,
        embedding_path,
        embedding_size: int,
        encode_feature_length: int,
        encode_token_capacity: int,
        *,
        lm_head_path=None,
        perf=None,
        sampler: TokenSampler | None = None,
    ):
        if embedding_size <= 0 or encode_feature_length <= 0 or encode_token_capacity <= 0:
            raise ValueError(
                "embedding_size, encode_feature_length, and encode_token_capacity must be positive"
            )
        from transformers import AutoProcessor, AutoTokenizer

        self.processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                processor_path, trust_remote_code=True
            )
        weight = _load_state_tensor(embedding_path)
        if weight.ndim == 1:
            weight = weight.reshape(-1, embedding_size)
        if weight.ndim != 2 or weight.shape[1] != embedding_size:
            raise ValueError("embedding must have shape (vocab, embedding_size)")
        self.embedding_weight = np.ascontiguousarray(weight, dtype=np.float32)
        if lm_head_path is not None and Path(lm_head_path).is_file():
            lm_weight = _load_state_tensor(lm_head_path)
        else:
            lm_weight = self.embedding_weight
        lm_weight = np.asarray(lm_weight)
        if lm_weight.ndim != 2 or lm_weight.shape[1] != embedding_size:
            raise ValueError("lm_head must have shape (vocab, embedding_size)")
        if lm_weight.shape[0] != self.embedding_weight.shape[0]:
            raise ValueError("lm_head vocabulary does not match embedding vocabulary")
        self.lm_head_weight = np.ascontiguousarray(lm_weight, dtype=np.float32)
        self.embedding_size = embedding_size
        self.encode_feature_length = encode_feature_length
        self.encode_token_capacity = encode_token_capacity
        self.perf = perf
        self.sampler = sampler or TokenSampler()
        self.audio_token_id = int(
            getattr(self.processor, "audio_token_id", None)
            or self.tokenizer.convert_tokens_to_ids(AUDIO_PAD_TOKEN)
        )
        eos = self.tokenizer.eos_token_id
        eos = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        self._eos_token_ids = frozenset(int(token) for token in eos if token is not None)
        self.hop_length = int(getattr(self.processor.feature_extractor, "hop_length", 160))
        self.merge_size = int(getattr(self.processor, "audio_merge_size", AUDIO_MERGE_SIZE))
        self.n_samples = int(
            getattr(self.processor.feature_extractor, "n_samples", encode_feature_length * self.hop_length)
        )

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._eos_token_ids

    @staticmethod
    def _load_audio(audio) -> np.ndarray:
        if isinstance(audio, np.ndarray):
            return np.asarray(audio, dtype=np.float32).reshape(-1)
        import torchaudio

        if not Path(audio).exists():
            raise FileNotFoundError(f"Audio file {audio} does not exist.")
        waveform, sample_rate = _load_waveform(str(audio))
        waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform.squeeze(0)
        if sample_rate != SAMPLING_RATE:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sample_rate, new_freq=SAMPLING_RATE
            )
        return _as_numpy(waveform).astype(np.float32, copy=False)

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
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.encode_feature_length:
            raise ValueError("feature extractor must produce [mel, encode_feature_length]")
        return np.ascontiguousarray(features[None, ...], dtype=np.float32)

    def preprocess(self, audio, prompt: str | None = None) -> MossTranscribeDiarizePreparedRequest:
        audio_array = self._load_audio(audio)
        if audio_array.size == 0:
            raise ValueError("audio must not be empty")
        instruction = DEFAULT_PROMPT if prompt is None else prompt
        if not isinstance(instruction, str):
            raise TypeError("prompt must be a string or None")
        instruction = instruction.strip() or DEFAULT_PROMPT
        chunks = []
        for index, start in enumerate(range(0, audio_array.size, self.n_samples)):
            chunk = audio_array[start : start + self.n_samples]
            token_len = audio_token_length(len(chunk), self.hop_length, self.merge_size)
            if token_len > self.encode_token_capacity:
                raise ValueError("audio token length exceeds encoder capacity")
            chunks.append(
                MossTranscribeDiarizeFeatureChunk(
                    input_features=self._extract_features(chunk),
                    token_length=token_len,
                    chunk_index=index,
                )
            )
        if not chunks:
            raise ValueError("audio produced no feature chunks")
        return MossTranscribeDiarizePreparedRequest(
            instruction,
            tuple(chunks),
            audio_array.size / SAMPLING_RATE,
        )

    def build_encode_inputs(
        self, chunk: MossTranscribeDiarizeFeatureChunk
    ) -> MossTranscribeDiarizeEncodeInputs:
        features = np.asarray(chunk.input_features, dtype=np.float32)
        if (
            features.ndim != 3
            or features.shape[0] != 1
            or features.shape[2] != self.encode_feature_length
            or not 0 < chunk.token_length <= self.encode_token_capacity
        ):
            raise ValueError("encode features must be [1, mel, encode_feature_length] within capacity")
        return MossTranscribeDiarizeEncodeInputs(
            np.ascontiguousarray(features),
            chunk.token_length,
            chunk.chunk_index,
        )

    def _prompt_ids(self, prompt: str, num_audio_tokens: int) -> np.ndarray:
        apply = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply):
            text = apply(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio"},
                            {"type": "text", "text": prompt},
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
                f"{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        expand = getattr(self.processor, "_expand_audio_token", None)
        if not callable(expand):
            raise RuntimeError("processor missing _expand_audio_token")
        max_length = int(getattr(self.tokenizer, "model_max_length", 0) or 131072)
        ids = expand(text, int(num_audio_tokens), max_length)
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim == 2:
            if ids.shape[0] != 1:
                raise ValueError("expanded prompt must be batch-1")
            ids = ids[0]
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("expanded prompt must be a non-empty token sequence")
        return ids

    def merge_encode(
        self,
        prepared: MossTranscribeDiarizePreparedRequest,
        outputs: tuple[MossTranscribeDiarizeEncodeOutputs, ...],
    ) -> PrefillInputs:
        if len(outputs) != len(prepared.feature_chunks):
            raise ValueError("encode outputs do not match prepared feature chunks")
        parts = []
        for chunk, output in zip(prepared.feature_chunks, outputs):
            if output.chunk_index != chunk.chunk_index:
                raise ValueError("encode output chunk_index does not match the input chunk")
            if output.token_length != chunk.token_length:
                raise ValueError("encode output token_length does not match the input chunk")
            audio_embeds = _as_numpy(output.embeddings)
            if audio_embeds.ndim == 3:
                if audio_embeds.shape[0] != 1:
                    raise ValueError("encode embeddings must be batch-1")
                audio_embeds = audio_embeds[0]
            if (
                audio_embeds.ndim != 2
                or audio_embeds.shape[1] != self.embedding_size
                or audio_embeds.shape[0] < chunk.token_length
            ):
                raise ValueError("encode embeddings do not contain the valid audio tokens")
            parts.append(np.asarray(audio_embeds[: chunk.token_length], dtype=np.float16))
        audio_embeds = np.concatenate(parts, axis=0)
        input_ids = self._prompt_ids(prepared.prompt, audio_embeds.shape[0])
        if np.any(input_ids < 0) or np.any(input_ids >= self.embedding_weight.shape[0]):
            raise ValueError("input token ID is outside the embedding vocabulary")
        pad_mask = input_ids == self.audio_token_id
        if int(pad_mask.sum()) != audio_embeds.shape[0]:
            raise RuntimeError(
                "audio embeddings and audio-pad positions do not match: "
                f"{audio_embeds.shape[0]} vs {int(pad_mask.sum())}"
            )
        fused = self.embedding_weight[input_ids].copy()
        fused[pad_mask] = audio_embeds.astype(fused.dtype, copy=False)
        return PrefillInputs(
            np.ascontiguousarray(fused[None, ...], dtype=np.float16),
            int(fused.shape[0]),
        )

    def build_prefill_inputs(self, prepared: PrefillInputs) -> PrefillInputs:
        return prepared

    def build_decode_inputs(self, token_id: int) -> DecodeInputs:
        if not 0 <= token_id < self.embedding_weight.shape[0]:
            raise ValueError("token_id is outside the embedding vocabulary")
        return DecodeInputs(
            np.ascontiguousarray(
                self.embedding_weight[token_id : token_id + 1].reshape(1, 1, -1),
                dtype=np.float16,
            )
        )

    def _project_hidden(self, hidden) -> np.ndarray:
        values = np.asarray(hidden, dtype=np.float32)
        if values.ndim == 3:
            values = values[:, -1, :]
        elif values.ndim == 2:
            values = values[-1:]
        elif values.ndim == 1:
            values = values.reshape(1, -1)
        else:
            raise ValueError("hidden states must have a feature dimension")
        if values.shape[-1] != self.lm_head_weight.shape[1]:
            raise ValueError("hidden size does not match lm_head")
        return values @ self.lm_head_weight.T

    def sample_prefill_outputs(self, outputs: PrefillOutputs, context: SamplingContext):
        return self.sampler.sample(self._project_hidden(outputs.logits), context)

    def sample_decode_outputs(self, outputs: DecodeOutputs, context: SamplingContext):
        return self.sampler.sample(self._project_hidden(outputs.logits), context)

    def decode_text(
        self, token_ids: tuple[int, ...], emitted_text: str, *, final: bool = False
    ) -> str:
        text = self.tokenizer.decode(list(token_ids), skip_special_tokens=True)
        if not final and "\ufffd" in text[len(emitted_text) :]:
            return ""
        if text.startswith(emitted_text):
            return text[len(emitted_text) :]
        return ""
