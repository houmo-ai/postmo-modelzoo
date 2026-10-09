#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: token2wav_frontend.py
# Description:
#   Host-side audio features, TTS text merging and HiFT source helpers for MiniCPM-o-4.5.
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

"""Host-side helpers around the MiniCPM-o-4.5 speech engines.

The speaker / speech-tokenizer / Flow / HiFT engines consume features that the
official ``Token2wav`` host computes in PyTorch; they are reimplemented here so
the demos do not import the ``s3tokenizer`` / ``stepaudio2`` packages:

- ``log_mel_spectrogram``: Whisper-style 128-bin log-mel at 16 kHz (speech tokenizer input).
- ``speaker_fbank``: mean-normalized 80-bin Kaldi fbank at 16 kHz (campplus input).
- ``prompt_mel_spectrogram``: CosyVoice 80-bin mel at 24 kHz (Flow prompt feature).
- ``merge_tts_byte_tokens``: merges LLM byte-fragment tokens into whole characters for the TTS.
- ``hift_source``: the HiFT harmonic source generated from the part1 F0 in FP32.
- ``hift_stft``: the HiFT source STFT, run on the host because XH2 has no STFT operator.
"""

import math
import os
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SPEECH_TOKENIZER_SAMPLE_RATE = 16000
PROMPT_MEL_SAMPLE_RATE = 24000

# HiFT ``SourceModuleHnNSF`` / ``SineGen2`` settings of the Token2Wav checkpoint.
HIFT_SAMPLE_RATE = 24000
HIFT_UPSAMPLE_SCALE = 480
HIFT_HARMONIC_COUNT = 9  # fundamental + 8 overtones
HIFT_SINE_AMP = 0.1
HIFT_NOISE_STD = 0.003
HIFT_VOICED_THRESHOLD = 10.0


@lru_cache(maxsize=4)
def _mel_filters(sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: Optional[float]) -> torch.Tensor:
    from librosa.filters import mel as librosa_mel

    filters = librosa_mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    return torch.from_numpy(filters).float()


def load_audio(path: str, sample_rate: int = SPEECH_TOKENIZER_SAMPLE_RATE) -> torch.Tensor:
    """Load a mono waveform at ``sample_rate`` (``s3tokenizer.load_audio``)."""
    import torchaudio

    waveform, source_rate = torchaudio.load(path)
    if source_rate != sample_rate:
        waveform = torchaudio.transforms.Resample(source_rate, sample_rate)(waveform)
    return waveform[0].float()


def to_waveform(audio, sample_rate: int = SPEECH_TOKENIZER_SAMPLE_RATE) -> torch.Tensor:
    """Accept a path, numpy array or tensor and return a mono float waveform."""
    if isinstance(audio, str):
        return load_audio(audio, sample_rate)
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio)
    audio = audio.float()
    if audio.ndim > 1:
        audio = audio.mean(dim=0)
    return audio


def log_mel_spectrogram(audio: torch.Tensor, n_mels: int = 128) -> torch.Tensor:
    """Whisper-style log-mel used by the speech tokenizer. Returns [n_mels, T].

    Matches ``s3tokenizer.log_mel_spectrogram``: 400-point STFT with hop 160,
    the last frame dropped, power magnitudes, log10, an 8 dB dynamic-range floor
    relative to the per-utterance maximum, then scaled to roughly [0, 1].
    """
    audio = audio.float()
    window = torch.hann_window(400, device=audio.device)
    spectrum = torch.stft(audio, 400, 160, window=window, return_complex=True)
    magnitudes = spectrum[..., :-1].abs() ** 2
    filters = _mel_filters(SPEECH_TOKENIZER_SAMPLE_RATE, 400, n_mels, 0.0, None).to(audio.device)
    mel = filters @ magnitudes
    log_mel = torch.clamp(mel, min=1e-10).log10()
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
    return (log_mel + 4.0) / 4.0


def speaker_fbank(audio: torch.Tensor) -> torch.Tensor:
    """Mean-normalized 80-bin Kaldi fbank for the campplus graph. [T, 80]."""
    import torchaudio.compliance.kaldi as kaldi

    feat = kaldi.fbank(
        audio.unsqueeze(0),
        num_mel_bins=80,
        dither=0,
        sample_frequency=SPEECH_TOKENIZER_SAMPLE_RATE,
    )
    return feat - feat.mean(dim=0, keepdim=True)


def prompt_mel_spectrogram(
    audio: torch.Tensor,
    n_fft: int = 1920,
    num_mels: int = 80,
    sample_rate: int = PROMPT_MEL_SAMPLE_RATE,
    hop_size: int = 480,
    win_size: int = 1920,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> torch.Tensor:
    """CosyVoice 24 kHz mel used as the flow ``prompt_feat``. Returns [1, 80, T].

    Matches ``flashcosyvoice.utils.audio.mel_spectrogram``: reflect-pad by
    ``(n_fft - hop_size) / 2``, non-centered STFT, magnitude, mel projection,
    then log compression with a 1e-5 floor.
    """
    audio = audio.float().reshape(1, -1)
    pad = int((n_fft - hop_size) / 2)
    padded = F.pad(audio.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    window = torch.hann_window(win_size, device=audio.device)
    spectrum = torch.stft(
        padded,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    magnitudes = torch.sqrt(torch.view_as_real(spectrum).pow(2).sum(-1) + 1e-9)
    filters = _mel_filters(sample_rate, n_fft, num_mels, fmin, fmax).to(audio.device)
    mel = torch.matmul(filters, magnitudes)
    return torch.log(torch.clamp(mel, min=1e-5))


@lru_cache(maxsize=1)
def _byte_decoder() -> dict:
    """Byte-level BPE alphabet -> raw byte (the inverse of GPT-2 ``bytes_to_unicode``)."""
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    return {char: byte for byte, char in bytes_to_unicode().items()}


def merge_tts_byte_tokens(
    tokenizer, token_ids: Sequence[int], hold_incomplete_tail: bool = False
) -> Tuple[List[int], List[int], int]:
    """Merge byte-fragment tokens of the TTS text span into whole-character tokens.

    Why: the LLM tokenizer is a byte-level BPE (Qwen2). When the LLM writes a
    CJK character right after a space, e.g. the "， 柳" / "。 燕" of a poem, the
    vocabulary has no "space + character" token, so the character comes out as
    two or three UTF-8 byte fragments (" \xe6" + "\x9f\xb3" instead of "柳").
    The decoded text is still correct, but the TTS reads ``emb_text`` per token:
    a byte fragment carries no reliable pronunciation and the hidden states at
    those positions are ambiguous, so the character is mispronounced ("柳绿" is
    spoken as "听绿"/"青绿", "燕语" as "常雨"/"刚雨"). The same misreading
    happens with the official FP32 HF TTS and FP32 Token2Wav and with either
    ``tts_do_sample`` setting, so it is not a quantization or sampling issue.

    What it does: consecutive tokens whose bytes form an incomplete UTF-8
    sequence are grouped until the bytes decode to whole characters. A group of
    several tokens is decoded, its leading whitespace is dropped (it is never
    spoken) and the text is re-encoded, which yields the ordinary character
    tokens. Each new token takes the LLM hidden state of one of the group's last
    positions, which have attended to every byte of the character. Single
    tokens, complete text and special tokens are passed through unchanged, so
    ordinary text gives exactly the official TTS condition.

    Deviation from the official flow: ``MiniCPMO._generate_speech_non_streaming``
    and the duplex ``streaming_generate`` feed the raw LLM tokens. Here the
    token count and the hidden-state positions of merged groups differ from
    them, and picking the group's last hidden states is a heuristic: the LLM
    never produced a hidden state for the whole-character token itself.

    Without it, every character the LLM emits as byte fragments (common after a
    space in poems and lists, depending on the decoding) is mispronounced.

    ``hold_incomplete_tail`` is for streaming: a character whose bytes are split
    across two decode units is not emitted until its last byte arrives.

    Returns ``(token_ids, positions, consumed)``: the merged tokens, the index in
    ``token_ids`` whose hidden state each merged token uses, and the number of
    input tokens covered (less than ``len(token_ids)`` only for a held tail).
    """
    byte_decoder = _byte_decoder()
    special_ids = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}))
    merged: List[int] = []
    positions: List[int] = []
    group: List[int] = []
    group_bytes = b""

    def flush_raw() -> None:
        merged.extend(int(token_ids[index]) for index in group)
        positions.extend(group)

    for index, token in enumerate(token_ids):
        token = int(token)
        piece = tokenizer.convert_ids_to_tokens(token)
        if token in special_ids or not all(char in byte_decoder for char in piece):
            flush_raw()
            group, group_bytes = [], b""
            merged.append(token)
            positions.append(index)
            continue
        group.append(index)
        group_bytes += bytes(byte_decoder[char] for char in piece)
        try:
            text = group_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            if error.reason == "unexpected end of data":
                continue  # an incomplete character: wait for its next bytes
            flush_raw()  # invalid bytes: keep the tokens as they are
            group, group_bytes = [], b""
            continue
        if len(group) == 1:
            merged.append(token)
            positions.append(index)
        else:
            new_ids = tokenizer.encode(text.lstrip() or text, add_special_tokens=False)
            tail = group[-len(new_ids):] if len(new_ids) <= len(group) else [group[-1]] * len(new_ids)
            merged.extend(new_ids)
            positions.extend(tail)
        group, group_bytes = [], b""

    consumed = len(token_ids)
    if group:
        if hold_incomplete_tail:
            consumed = group[0]
        else:
            flush_raw()
    return merged, positions, consumed


def load_hift_source_linear(model_dir: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load the HiFT source ``l_linear`` (harmonics -> excitation) from ``hift.pt``."""
    state = torch.load(
        os.path.join(model_dir, "assets", "token2wav", "hift.pt"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    return state["m_source.l_linear.weight"].float().clone(), state["m_source.l_linear.bias"].float().clone()


def hift_source(
    f0: torch.Tensor,
    phase_noise: torch.Tensor,
    source_noise: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_bias: torch.Tensor,
) -> torch.Tensor:
    """Generate the HiFT source excitation ``[1, 1, frames * 480]`` from F0 in FP32.

    Reproduces ``HiFTGenerator.f0_upsamp`` + ``SourceModuleHnNSF`` with the
    random initial phase and Gaussian noise fixed by ``phase_noise`` /
    ``source_noise``; noise beyond ``source_noise`` leaves the tail at zero.
    """
    f0 = F.interpolate(f0.float().cpu().reshape(1, 1, -1), scale_factor=HIFT_UPSAMPLE_SCALE, mode="nearest")
    f0 = f0.transpose(1, 2)
    harmonics = torch.arange(1, HIFT_HARMONIC_COUNT + 1, dtype=torch.float32).view(1, 1, -1)
    rad_values = (f0 * harmonics / HIFT_SAMPLE_RATE) % 1
    rad_values[:, :1, :] += phase_noise.float().cpu().unsqueeze(1)
    reduced = F.interpolate(rad_values.transpose(1, 2), scale_factor=1 / HIFT_UPSAMPLE_SCALE, mode="linear")
    phase = torch.cumsum(reduced.transpose(1, 2), dim=1) * (2 * math.pi)
    phase = F.interpolate(
        phase.transpose(1, 2) * HIFT_UPSAMPLE_SCALE, scale_factor=HIFT_UPSAMPLE_SCALE, mode="linear"
    ).transpose(1, 2)

    length = min(int(phase.shape[1]), int(source_noise.shape[1]))
    uv = (f0[:, :length] > HIFT_VOICED_THRESHOLD).float()
    noise_amplitude = uv * HIFT_NOISE_STD + (1 - uv) * HIFT_SINE_AMP / 3
    sine_waves = torch.sin(phase[:, :length]) * HIFT_SINE_AMP
    sine_waves = sine_waves * uv + noise_amplitude * source_noise[:, :length].float().cpu()
    sine_waves = F.pad(sine_waves, (0, 0, 0, int(f0.shape[1]) - length))
    return torch.tanh(F.linear(sine_waves, linear_weight, linear_bias)).transpose(1, 2)


def hift_stft(
    source: torch.Tensor,
    *,
    n_fft: int,
    hop_length: int,
    target_device: torch.device,
    target_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Run the HiFT source STFT on CPU, between the split HiFT graphs.

    The XH2 target has no STFT operator, so the HiFT vocoder is exported as
    ``part1`` (F0 prediction) and ``part2`` (waveform synthesis) and the host
    source excitation is transformed here. Layout matches the exported ``part2``
    input ``source_stft``: real and imaginary parts concatenated along the
    frequency axis, i.e. ``[batch, 2 * (n_fft // 2 + 1), frames]``.
    """
    host_source = source.detach().to(device="cpu", dtype=torch.float32)
    if host_source.ndim == 3:
        host_source = host_source.squeeze(1)
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device="cpu")
    spectrum = torch.stft(
        host_source,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    source_stft = torch.cat((spectrum.real, spectrum.imag), dim=1)
    return source_stft.to(device=target_device, dtype=target_dtype)


def speech_token_length(mel_frames: int) -> int:
    """Valid speech-tokenizer output length for ``mel_frames`` input frames.

    Reproduces the official downsampling arithmetic so the padded static graph
    output can be trimmed back to the real token count.
    """
    length = (mel_frames - 3) // 2 + 1
    length = length - 3 + 2
    return int(length // 2 + 1)


def prepare_flow_prompt(
    prompt_tokens: torch.Tensor,
    prompt_mel: torch.Tensor,
    up_rate: int,
) -> torch.Tensor:
    """Replicate-pad the prompt mel to ``num_prompt_tokens * up_rate`` frames.

    The flow frontend consumes one mel frame per upsampled token, so a prompt
    whose mel is slightly short (the tail STFT frame) is edge-padded exactly as
    the reference host does.
    """
    target = int(prompt_tokens.shape[1]) * up_rate
    frames = int(prompt_mel.shape[1])
    if frames == target:
        return prompt_mel
    if frames > target:
        return prompt_mel[:, :target]
    return F.pad(prompt_mel, (0, 0, 0, target - frames), mode="replicate")


def write_wav(path: str, waveform: torch.Tensor, sample_rate: int = PROMPT_MEL_SAMPLE_RATE) -> Tuple[float, float]:
    """Write a float waveform as 16-bit PCM; returns (duration_s, rms)."""
    import soundfile as sf

    samples = waveform.detach().float().cpu().reshape(-1).numpy()
    samples = np.clip(samples, -1.0, 1.0)
    sf.write(path, samples, sample_rate, subtype="PCM_16")
    duration = float(samples.size / sample_rate) if sample_rate else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    return duration, rms


__all__ = [
    "PROMPT_MEL_SAMPLE_RATE",
    "SPEECH_TOKENIZER_SAMPLE_RATE",
    "hift_stft",
    "load_audio",
    "log_mel_spectrogram",
    "prepare_flow_prompt",
    "prompt_mel_spectrogram",
    "speaker_fbank",
    "speech_token_length",
    "to_waveform",
    "write_wav",
]
