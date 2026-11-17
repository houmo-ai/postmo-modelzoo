#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo_stream.py
# Description:
#   MiniCPM-o-4.5 full-duplex streaming omni demo with HMM engines on XH2 via tcim_lite.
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
import contextlib
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tcim_lite
import torch
from loguru import logger

from hmatc.utils.utils import first_not_none, get_model_configs

from base_utils import (
    AUDIO_POOL_STEP,
    CFM_CFG_RATE,
    CFM_TIMESTEPS,
    DECODER_PAIRS,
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
DEFAULT_SYSTEM_PROMPT = "Streaming Omni Conversation."
# The duplex model takes its task from the system prompt: a question fed with
# the user audio is not enough to switch it to transcription or translation.
ASR_TASK_PROMPT = "你是一个语音识别助手，请将用户的中文语音准确转写为纯文本。"
TRANSLATE_TASK_PROMPT = "你是一个语音翻译助手，请将用户的英文语音准确翻译成中文。"

# Streaming audio input (``MiniCPMODuplex`` defaults): 1 s units, a 1035 ms
# first chunk and 20 ms (2 mel frames) of CNN context on each side.
AUDIO_CHUNK_MS = 1000
AUDIO_FIRST_CHUNK_MS = 1035
AUDIO_CNN_REDUNDANCY_MS = 20
AUDIO_PREFIX_OVERLAP_FIRST = 0
AUDIO_PREFIX_OVERLAP_LATER = 2
AUDIO_SUFFIX_OVERLAP = 2
UNIT_SAMPLES = int(AUDIO_CHUNK_MS * SPEECH_TOKENIZER_SAMPLE_RATE / 1000)

# Duplex text decoding (``MiniCPMODuplex`` + ``StreamDecoder.decode`` defaults).
DUPLEX_TEMPERATURE = 0.7
DUPLEX_TOP_K = 100
DUPLEX_TOP_P = 0.8
DUPLEX_REPETITION_PENALTY = 1.05
DUPLEX_REPETITION_WINDOW = 512
# First-audible optimization (Plan 1): the first speaking unit of a turn often
# yields only one or two spoken tokens, so its TTS chunk is padded to the
# Token2Wav first-chunk threshold with silence codes and the real codes slip to
# the next unit, which pushes the first audible speech one unit (~1 s) behind the
# first waveform. To keep the first audible close to the first audio, the first
# speaking unit must produce at least ``DUPLEX_FIRST_UNIT_MIN_SPOKEN`` spoken
# tokens: while it is below the floor the independent ``<|chunk_eos|>`` first draw
# is declined so decoding continues. Blocking ``<|chunk_eos|>`` alone pushes the
# model toward ``<|turn_eos|>`` instead of more text (it would truncate the
# reply). With the default ``--first_unit_no_barge=unit``, ``<|turn_eos|>`` stays
# blocked throughout the first speaking unit, even after the floor is met;
# only ``<|chunk_eos|>`` is released at the floor. The ``floor`` policy releases
# both at the floor, while ``off`` never blocks ``<|turn_eos|>``.
# ``DUPLEX_FIRST_UNIT_MAX_SPOKEN``
# caps the first unit so holding off its end does not let it run long and delay
# the TTS. Later units keep the original behaviour (they may end or yield at once).
DUPLEX_FIRST_UNIT_MIN_SPOKEN = 4
DUPLEX_FIRST_UNIT_MAX_SPOKEN = 8

# Duplex TTS (``MiniCPMODuplex.streaming_generate``): one unit yields 25 codes
# (1 s of speech); the 26th sampled code is discarded, as ``generate_chunk`` does.
TTS_UNIT_CODES = 25
# Extra empty-condition chunks allowed after <|turn_eos|> to finish unspoken text.
TTS_MAX_DRAIN_CHUNKS = 8
# Drain cap: codes one spoken character may take (slow speech, ~3.6 characters
# per second at 25 codes per second, so real speech is never cut) plus a margin.
# Past it the empty drain condition holds no text and the TTS babbles.
TTS_DRAIN_CODES_PER_CHAR = 7.0
TTS_DRAIN_MARGIN_CODES = 6
# Fade-out at the end of a turn whose drain was cut by the cap.
TTS_DRAIN_FADE_MS = 50
# Inside the drained tail, a silence at least this long that is followed by more
# sound ends the turn: the speech is over and the TTS babbles on the empty
# condition (a short "嗯" after the last sentence). Clause pauses are shorter.
TTS_DRAIN_GAP_MS = 400
# Silence kept after the speech when the tail is cut at such a gap.
TTS_DRAIN_KEEP_MS = 150
# Chunks (condition + spoken codes) replayed into a TTS cache restarted mid-turn.
# The TTS lags the text, so the last chunks hold words not yet spoken.
TTS_RESTART_HISTORY_CHUNKS = 2
# Once the TTS cache is this close to full (share of its capacity), the restart
# waits for a pause punctuation: the unit's text after the last one is held for
# the next unit, which starts on a restarted cache. A cache filling up without
# any punctuation still restarts when full.
TTS_PAUSE_RESTART_WINDOW = 0.25
TTS_PAUSE_PUNCTUATION = frozenset("，。！？；：、,.!?;:…")
# LLM tokens kept free for one more unit beyond its decode slots, frame and
# question: <unit>, the 1 s audio tokens and </unit>.
UNIT_TOKEN_RESERVE = 64

# Streaming Token2Wav (official ``Token2wav.stream``).
TOKEN2WAV_CHUNK_CODES = 25
STREAM_SILENCE_TOKEN = 4218
STREAM_PREFIX_SILENCE_TOKENS = 3
# First audible latency: a 10 ms moving RMS of the played output above this.
AUDIBLE_RMS_WINDOW_MS = 10
AUDIBLE_RMS_THRESHOLD = 0.02
STREAM_RECENT_MEL_FRAMES = 100
# ``CausalConditionalCFM.rand_noise`` covers 600 s of 50 Hz mel frames.
STREAM_FLOW_NOISE_FRAMES = 50 * 600
# HiFT keeps 8 mel frames (160 ms) of left context and the matching 24 kHz source.
STREAM_HIFT_MEL_CACHE = 8

STREAM_ENGINE_ROLES: Tuple[EngineRole, ...] = (
    EngineRole("visual", "mm"),
    EngineRole("audio_prefill", "mm"),
    EngineRole("audio_decode", "mm"),
    EngineRole("prefill", "llm"),
    EngineRole("decode", "llm"),
    EngineRole("tts_prefill", "speech", speech=True),
    EngineRole("tts_decode", "speech", speech=True),
    EngineRole("speaker", "speech", speech=True),
    EngineRole("speech2tokenizer", "speech", speech=True),
    EngineRole("token2wav_flow_frontend_prompt", "speech", speech=True),
    EngineRole("token2wav_flow_decoder_prompt", "speech", speech=True),
    EngineRole("token2wav_flow_frontend_frontend", "speech", speech=True),
    EngineRole("token2wav_flow_decoder_estimator", "speech", speech=True),
    EngineRole("token2wav_hift_part1", "speech", speech=True),
    EngineRole("token2wav_hift_part2", "speech", speech=True),
)

# Engines that only turn the voice audio into its Token2Wav prompt; a valid
# --ref_audio_cache replaces their results, so they are not loaded at all.
VOICE_PROMPT_ROLES = (
    "speaker",
    "speech2tokenizer",
    "token2wav_flow_frontend_prompt",
    "token2wav_flow_decoder_prompt",
)
# Everything a cached voice depends on besides the wav itself and --seed.
VOICE_CACHE_ROLES = ("audio_prefill", "audio_decode") + VOICE_PROMPT_ROLES
VOICE_CACHE_VERSION = 1

# Engine pairs sharing one set of device cache buffers (decode binds to prefill).
STREAM_CACHE_PAIRS: Tuple[Tuple[str, str], ...] = DECODER_PAIRS + (("audio_prefill", "audio_decode"),)


@dataclass
class Token2WavStreamState:
    """Per-turn streaming Token2Wav state, restored from the prompt base cache.

    The Conformer and DiT attention caches live on the device (see
    ``_init_flow_device_cache``): the Flow graphs write each chunk into them in
    place, so the host keeps only their valid lengths and the small CNN caches.
    """

    conformer_cnn: np.ndarray
    conformer_valid: int
    estimator_cnn: np.ndarray
    estimator_valid: int
    hift_mel: np.ndarray = field(default_factory=lambda: np.zeros((1, 80, 0), dtype=np.float32))
    hift_source: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 0), dtype=np.float32))
    hift_speech: np.ndarray = field(default_factory=lambda: np.zeros((1, 0), dtype=np.float32))


@dataclass
class DuplexSegment:
    """One user utterance: 16 kHz speech plus an optional camera image / text.

    The image stays on camera for every unit of the segment, including the
    silence units that follow the speech while the model answers.
    """

    audio: np.ndarray
    image: Any = None
    question: Optional[str] = None
    name: str = ""


@dataclass
class DuplexUnitResult:
    unit: int
    is_listen: bool
    text: str
    end_of_turn: bool
    waveform: Optional[np.ndarray]
    raw: str = ""
    n_codes: int = 0
    # Seconds per stage (see STREAM_STAGES) and the items each stage processed.
    stage_times: Dict[str, float] = field(default_factory=dict)
    stage_counts: Dict[str, int] = field(default_factory=dict)
    # Wall time of the whole unit, from receiving its audio to its waveform.
    wall: float = 0.0
    # Seconds from the unit start to: its audio encoded ("audio_done"), its
    # first spoken text token sampled ("first_text"), its first non-empty
    # Token2Wav waveform ("first_audio") and its whole waveform returned, i.e.
    # ready to play ("audio_ready"). Absent events are not recorded.
    marks: Dict[str, float] = field(default_factory=dict)
    # The waveform holds only silence codes (the padded first chunk of a turn,
    # see ``unit_waveform``); it is not part of the turn's speech.
    silence_only: bool = False


# ═══════════════════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════════════════
def get_args() -> argparse.Namespace:
    # fmt: off
    p = argparse.ArgumentParser(description="MiniCPM-o-4.5 xh2 full-duplex streaming HMM demo (tcim_lite)")
    p.add_argument("--config", dest="config_path", type=str, default=DEFAULT_CONFIG_PATH,
                   help="path to config.yaml")
    p.add_argument("--model_name", dest="model_name", type=str, default=None,
                   help="model name")
    p.add_argument("--model_size", dest="model_size", type=str, default=None,
                   help="model size")
    p.add_argument("--model_dir", dest="model_dir", type=str, default=None,
                   help="hf model dir (processor / tokenizer / token2wav assets)")
    p.add_argument("--embedding_path", dest="embedding_path", type=str,
                   default=DEFAULT_HMQUANT_DIR,
                   help="houmo embedding weight path (hmquant dir)")
    p.add_argument("--hmm_dir", dest="hmm_dir", type=str, default=DEFAULT_HMM_DIR,
                   help="directory with the stream-mode HMM engines")
    for role in STREAM_ENGINE_ROLES:
        p.add_argument(f"--{role.name}_path", dest=f"{role.name}_path", type=str, default=None,
                       help=f"houmo {role.name} model path")
    p.add_argument("--run_device_num", type=int, default=1, choices=[1, 2],
                   help="run device number; 1 loads all engines on device_id and "
                        "shares one WeightManager, 2 splits LLM from other engines")
    p.add_argument("--device_id", dest="device_id", type=int, default=0,
                   help="Houmo device index")
    p.add_argument("--generate_audio", action=argparse.BooleanOptionalAction,
                   dest="generate_audio", default=True,
                   help="generate speech with the TTS + Token2Wav engines")
    p.add_argument("--output_dir", dest="output_dir", type=str,
                   default=str(SCRIPT_DIR / "demo_stream_output"),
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
                   help="text fed with the last speech unit of the user segment")
    p.add_argument("--system_prompt", type=str, default=None,
                   help="duplex system prompt placed before the reference voice; omitted selects "
                        f"'{DEFAULT_SYSTEM_PROMPT}' plus the asr/translate task instruction")
    p.add_argument("--ref_audio", dest="ref_audio", type=str, default=DEFAULT_REF_AUDIO,
                   help="reference voice wav for TTS; empty/None clones the input audio instead")
    p.add_argument("--ref_audio_in_prompt", action="store_true",
                   help="also place --ref_audio in the system prompt; the conversational examples "
                        "always do, asr/translate only with this flag")
    p.add_argument("--ref_audio_cache", type=str, default=None,
                   help="voice cache .pt from --save_ref_audio_cache; when it exists and matches the voice "
                        "audio, --seed and the engines, the ref audio pipeline is skipped")
    p.add_argument("--save_ref_audio_cache", type=str, default=None,
                   help="write the voice cache (LLM audio embeddings + Token2Wav prompt cache) to this .pt")
    p.add_argument("--max_new_speak_tokens_per_chunk", type=int, default=20,
                   help="LLM decode slots per 1 s unit (the last slot is <|chunk_eos|>)")
    p.add_argument("--max_silence_units", type=int, default=30,
                   help="silence units fed after each user segment while waiting for the reply to start")
    p.add_argument("--max_reply_units", type=int, default=120,
                   help="cap on the units of one reply (the turn normally ends with <|turn_eos|>); "
                        "0 lets the reply run until <|turn_eos|> or the LLM context is full")
    p.add_argument("--decode_mode", type=str, default="sampling", choices=["sampling", "greedy"],
                   help="duplex text decoding mode (official default: sampling)")
    p.add_argument("--legacy_first_unit", action="store_true",
                   help="restore the original first-speaking-unit behaviour: do not force extra spoken "
                        "tokens and do not block <|turn_eos|>, and left-pad a short first TTS chunk with "
                        "silence codes. Default (flag off): keep the first unit speaking to the min floor, "
                        "block its <|turn_eos|>, and cap it, so the first audible speech stays in this unit")
    p.add_argument("--trim_lead_silence", action=argparse.BooleanOptionalAction, default=True,
                   help="cut the artificial silence ahead of each turn's first TTS code: the 160 ms HiFT "
                        "first-chunk pad, the 3 look-ahead prefix codes and the 1-4 codes padded onto a "
                        "short first chunk; an all-silence chunk is not run (TTS-sampled silence is kept)")
    p.add_argument("--first_unit_min_spoken", type=int, default=DUPLEX_FIRST_UNIT_MIN_SPOKEN,
                   help="Plan 1: min spoken tokens on a turn's first speaking unit so its TTS chunk "
                        "clears the Token2Wav first-chunk threshold without silence padding (0 disables)")
    p.add_argument("--first_unit_max_spoken", type=int, default=DUPLEX_FIRST_UNIT_MAX_SPOKEN,
                   help="Plan 1: hard cap on spoken tokens of a turn's first speaking unit; at the cap the "
                        "unit ends with <|chunk_eos|> so a long first unit does not delay the TTS")
    p.add_argument("--first_unit_no_barge", type=str, default="unit",
                   choices=["unit", "floor", "off"],
                   help="Plan 1: block <|turn_eos|> on a turn's first speaking unit for the whole unit "
                        "('unit', default: still blocked after the min-spoken floor is met), "
                        "only until the floor is met ('floor'), or never ('off'); "
                        "ignored when --legacy_first_unit is set")
    p.add_argument("--listen_while_user_speaks", action="store_true",
                   help="force <|listen|> until the user's last speech unit (official force_listen); "
                        "asr/translate always do")
    p.add_argument("--seed", dest="seed", type=int, default=0,
                   help="seed for text/code sampling and Token2Wav noise")
    p.add_argument("--audible_rms", type=float, default=AUDIBLE_RMS_THRESHOLD,
                   help=f"RMS threshold ({AUDIBLE_RMS_WINDOW_MS} ms window, full scale 1.0) of the first "
                        "audible output for the First Audible Latency")
    p.add_argument("--threads", type=int, default=4,
                   help="torch host threads; sampling and HiFT host ops gain nothing from more, and "
                        "one thread per core stalls when other processes load the CPU")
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
    args.max_slice_nums = model_config.get("max_slice_nums", 1)

    prefix = f"{args.model_name}-{args.model_size}"
    for role in STREAM_ENGINE_ROLES:
        attr = f"{role.name}_path"
        if getattr(args, attr, None) is None:
            setattr(args, attr, os.path.join(args.hmm_dir, f"{prefix}_{role.name}.hmm"))

    args.data_dir = str(Path(args.data_dir).resolve())
    if args.ref_audio is None or args.ref_audio.strip().lower() in ("", "none"):
        args.ref_audio = None
    if args.max_new_speak_tokens_per_chunk < 2:
        raise ValueError("--max_new_speak_tokens_per_chunk must be at least 2")
    if args.max_reply_units < 0:
        raise ValueError("--max_reply_units must be >= 0 (0: unlimited)")
    return args


# ═══════════════════════════════════════════════════════════════════════════════
# Token2Wav cache layout helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _right_align(cache: np.ndarray, valid: int, capacity: int, axis: int) -> np.ndarray:
    """Place the first ``valid`` frames at the end of a zeroed fixed-capacity axis."""
    shape = list(cache.shape)
    shape[axis] = capacity
    packed = np.zeros(shape, dtype=np.float16)
    target = [slice(None)] * cache.ndim
    target[axis] = slice(capacity - valid, capacity)
    source = [slice(None)] * cache.ndim
    source[axis] = slice(0, valid)
    packed[tuple(target)] = cache[tuple(source)]
    return packed


def pack_conformer_cache(cache: np.ndarray, capacity: int, base_layers: int) -> np.ndarray:
    """Right-align the mixed-rate Conformer cache into the frontend's input capacity.

    The base Conformer layers store their half-rate cache twice along the frame
    axis (``repeat(..., 2)``), the up-sampled layers store one full-rate cache.
    Right alignment lets the graph mask the leading padding while keeping the
    distance between cached keys and the current chunk unchanged.
    """
    valid = int(cache.shape[3])
    half = valid // 2
    half_capacity = capacity // 2
    base_half = _right_align(cache[:base_layers, :, :, :half], half, half_capacity, axis=3)
    base = np.concatenate((base_half, base_half), axis=3)
    up = _right_align(cache[base_layers:], valid, capacity, axis=3)
    return np.concatenate((base, up), axis=0)


def upload_to_device(array: np.ndarray, info: Any, target: Any) -> None:
    """Copy a host array into an existing device tensor of the same layout."""
    host = np.ascontiguousarray(array.astype(np.dtype(info.dtype), copy=False))
    tcim_lite.runtime.Tensor(info=info, array=host).copy_to(target)


# ═══════════════════════════════════════════════════════════════════════════════
# Voice cache
# ═══════════════════════════════════════════════════════════════════════════════
def engine_identity(hmm_path: str) -> str:
    """Compiler option identity of an HMM (its ``.codegen.json``), else size + mtime.

    The option identity is only trusted from a completed build record; a record
    left in another state (e.g. ``building`` by an interrupted compile) or
    without ``primary`` falls back to the HMM file's size and mtime.
    """
    codegen = Path(hmm_path).with_suffix(".codegen.json")
    if codegen.is_file():
        with open(codegen, encoding="utf-8") as handle:
            record = json.load(handle)
        identity = (record.get("primary") or {}).get("option_identity")
        if record.get("state") == "complete" and identity:
            return str(identity)
        logger.warning(
            f"{codegen.name} is not a completed build record (state={record.get('state')!r}); "
            "identifying the HMM by size and mtime instead"
        )
    stat = os.stat(hmm_path)
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def voice_cache_key(args: argparse.Namespace, voice_audio: str) -> Dict[str, Any]:
    """What a cached voice was computed from; any change makes the cache stale.

    The Token2Wav base cache depends on --seed because the prompt CFM starts
    from the seeded Flow noise.
    """
    with open(voice_audio, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    return {
        "version": VOICE_CACHE_VERSION,
        "voice_sha256": digest,
        "seed": int(args.seed),
        "engines": {role: engine_identity(getattr(args, f"{role}_path")) for role in VOICE_CACHE_ROLES},
    }


def load_voice_cache(path: str, key: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load a voice cache, or return None (the voice is then computed) if missing or stale."""
    if not os.path.isfile(path):
        logger.info(f"Voice cache {path} not found; running the ref audio pipeline")
        return None
    cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    stale = [name for name, value in key.items() if cache.get("key", {}).get(name) != value]
    if stale:
        logger.warning(f"Voice cache {path} does not match {stale}; running the ref audio pipeline")
        return None
    logger.info(f"Voice cache loaded: {path} ({cache['voice_audio']})")
    return cache


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════════
class MiniCPMO45HmmDuplexPipeline(MiniCPMO45HmmBase):
    """Full-duplex streaming session over the stream-mode HMM engines.

    Follows the official ``MiniCPMODuplex`` protocol. The session is a sequence
    of 1 s units: each unit prefills ``<unit>``, the optional camera frame and
    1 s of user audio into the resident LLM KV cache, the model decides to keep
    listening or to speak, and a speaking unit yields 25 audio codes (1 s of
    speech) through the streaming TTS and Token2Wav. User audio is one
    continuous stream of 1 s chunks with the duplex CNN overlap; the reference
    voice is encoded like the official offline encoder (``encode_audio_offline``).
    Token2Wav mirrors the official ``Token2wav.stream``: the prompt base cache
    comes from the Flow prompt graphs (or the voice cache), and HiFT part1
    predicts F0 while the host generates the source in FP32.
    """

    ENGINE_ROLES = STREAM_ENGINE_ROLES
    CACHE_PAIRS = STREAM_CACHE_PAIRS

    def __init__(
        self,
        args: argparse.Namespace,
        voice_audio: Optional[str],
        voice_cache: Optional[Dict[str, Any]] = None,
    ):
        started = time.perf_counter()
        super().__init__(args, skip_roles=VOICE_PROMPT_ROLES if voice_cache is not None else ())
        # Once-per-session costs, and the per-unit stage times run_unit collects.
        self.session_times: Dict[str, float] = {"engine_load": time.perf_counter() - started}
        self.session_counts: Dict[str, int] = {}
        self._stage_times: Dict[str, float] = {}
        self._stage_counts: Dict[str, int] = {}
        self._unit_marks: Dict[str, float] = {}
        self._unit_started = time.perf_counter()
        ids = self.tokenizer.convert_tokens_to_ids
        self.unit_token_id = ids("<unit>")
        self.unit_end_token_id = ids("</unit>")
        self.image_start_token_id = ids("<image>")
        self.image_end_token_id = ids("</image>")
        self.slice_start_token_id = ids("<slice>")
        self.slice_end_token_id = ids("</slice>")
        self.listen_token_id = ids("<|listen|>")
        self.tts_bos_token_id = ids("<|tts_bos|>")
        self.chunk_eos_token_id = ids("<|chunk_eos|>")
        self.turn_eos_token_id = ids("<|turn_eos|>")
        self.chunk_terminator_ids = {self.listen_token_id, self.chunk_eos_token_id, ids("<|chunk_tts_eos|>")}
        # ``StreamDecoder`` forbids <|tts_pad|>, the tokenizer's bad tokens and
        # <|chunk_eos|> (the latter only after its independent pre-check).
        forbidden = [ids("<|tts_pad|>")] + list(getattr(self.tokenizer, "bad_token_ids", []) or [])
        forbidden.append(self.chunk_eos_token_id)
        self.forbidden_token_ids = torch.tensor(sorted(set(forbidden)), dtype=torch.long)
        self.text_generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
        self.code_generator = torch.Generator(device="cpu").manual_seed(int(args.seed))

        self.llm_length = 0
        self.unit_end_pending = False
        self.audio_cache_length = 0
        started = time.perf_counter()
        self._reset_decoder_cache("prefill")
        self.session_times["llm_cache_initialization"] = time.perf_counter() - started
        if self.generate_audio:
            self._init_noise()
            self._init_token2wav_host(voice_audio, voice_cache)

    @contextlib.contextmanager
    def _timed(self, stage: str, count: int = 0):
        """Add the elapsed time (and ``count`` processed items) to ``stage`` of the current unit."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self._stage_times[stage] = self._stage_times.get(stage, 0.0) + time.perf_counter() - started
            if count:
                self._stage_counts[stage] = self._stage_counts.get(stage, 0) + count

    def _mark(self, event: str) -> None:
        """Record the first time ``event`` happens in the current unit."""
        if event not in self._unit_marks:
            self._unit_marks[event] = time.perf_counter() - self._unit_started

    # ───────────────────────────── engine metadata ────────────────────────── #
    def _init_engine_meta(self) -> None:
        super()._init_engine_meta()
        audio_state = self.cache_state["audio_prefill"]
        self.audio_cache_names = audio_state.names
        prefill_audio = self.input_infos["audio_prefill"]
        self.audio_prefill_frames = int(prefill_audio["input_features"].shape[-1])
        self.audio_decode_frames = int(self.input_infos["audio_decode"]["input_features"].shape[-1])
        self.audio_query_capacity = int(prefill_audio["attention_mask"].shape[2])
        self.audio_cache_capacity = int(prefill_audio["attention_mask"].shape[3])
        logger.info(
            f"  LLM: prefill_chunk={self.prefill_chunk} ctx={self.llm_context_length} hidden={self.hidden_dims}"
        )
        logger.info(
            f"  Audio stream: frames={self.audio_prefill_frames}/{self.audio_decode_frames} "
            f"query={self.audio_query_capacity} cache={self.audio_cache_capacity}"
        )
        if not self.generate_audio:
            return

        if "token2wav_flow_frontend_prompt" in self.engines:
            prompt_infos = self.input_infos["token2wav_flow_frontend_prompt"]
            prompt_frontend = self.engines["token2wav_flow_frontend_prompt"]
            self.prompt_token_capacity = int(prompt_infos["tokens"].shape[1])
            self.prompt_mel_capacity = int(self.input_infos["token2wav_flow_decoder_prompt"]["x_cfg"].shape[2])
            # The prompt graphs take prompt + look-ahead tokens for the prompt mel only.
            self.pre_lookahead = self.prompt_token_capacity - self.prompt_mel_capacity // FLOW_UP_RATE
            base_att = prompt_frontend.get_output_info("conformer_base_att_cache")
            self.conformer_base_layers = int(base_att.shape[0])

        frontend_infos = self.input_infos["token2wav_flow_frontend_frontend"]
        self.flow_chunk_tokens = int(frontend_infos["tokens"].shape[1])
        self.conformer_capacity = int(frontend_infos["past_conformer_att_cache"].shape[3])
        decoder_infos = self.input_infos["token2wav_flow_decoder_estimator"]
        self.estimator_frame_capacity = int(decoder_infos["x_cfg"].shape[2])
        self.estimator_capacity = int(decoder_infos["past_estimator_att_cache"].shape[3])
        part1 = self.engines["token2wav_hift_part1"]
        self.hift_mel_cache = int(self.input_infos["token2wav_hift_part1"]["past_mel"].shape[-1])
        if self.hift_mel_cache != STREAM_HIFT_MEL_CACHE:
            raise RuntimeError(f"HiFT mel cache {self.hift_mel_cache} != official {STREAM_HIFT_MEL_CACHE}")
        self.hift_source_cache = self.hift_mel_cache * TOKEN2WAV_HOP_LENGTH
        # part1 emits F0 for the cached + current mel frames; the host source spans them.
        self.hift_source_length = int(part1.get_output_info("f0").shape[-1]) * TOKEN2WAV_HOP_LENGTH
        self.hift_source_linear = load_hift_source_linear(self.args.model_dir)
        logger.info(
            f"  Token2Wav stream: chunk_tokens={self.flow_chunk_tokens} "
            f"conformer_cap={self.conformer_capacity} estimator_cap={self.estimator_capacity} "
            f"frames={self.estimator_frame_capacity} hift_frames={self.hift_frame_capacity}"
        )

    def _init_noise(self) -> None:
        """Draw the Flow CFM and HiFT noise from one seeded generator (workflow order)."""
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(self.args.seed))
        self.flow_noise = torch.randn((1, 80, STREAM_FLOW_NOISE_FRAMES), generator=generator)
        phase_noise = torch.rand((1, HIFT_HARMONIC_COUNT), generator=generator)
        phase_noise[:, 0] = 0
        self.hift_phase_noise = phase_noise.to(torch.float16)
        self.hift_source_noise = torch.randn(
            (1, self.hift_source_length, HIFT_HARMONIC_COUNT), generator=generator
        ).to(torch.float16)

    # ─────────────────────────── streaming audio input ────────────────────── #
    def _zero_audio_cache(self) -> None:
        for name in self.audio_cache_names:
            self.engines["audio_prefill"].get_dev_input(name).set_zero()
        self.audio_cache_length = 0

    def _reset_audio_stream(self) -> None:
        """Start a new audio stream: zero the encoder cache and the mel processor."""
        self._zero_audio_cache()
        self.audio_chunk_idx = 0
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        self.processor.set_streaming_mode(
            mode="exact",
            chunk_ms=AUDIO_CHUNK_MS,
            first_chunk_ms=AUDIO_FIRST_CHUNK_MS,
            cnn_redundancy_ms=AUDIO_CNN_REDUNDANCY_MS,
            enable_sliding_window=True,
            slide_trigger_seconds=30.0,
            slide_stride_seconds=10.0,
        )
        self.processor.reset_streaming()

    def run_audio_chunk(self, mel: torch.Tensor) -> torch.Tensor:
        """Encode one streaming mel chunk into its audio token embeddings.

        The first chunk of a stream uses the prefill graph (no prefix overlap);
        later chunks use the decode graph with a 2-frame prefix overlap. When the
        encoder cache would overflow it is reset and the chunk keeps the decode
        geometry, as the official ``get_audio_embedding_streaming`` does.

        Both graphs append this chunk's rows in place to the shared ``past_*``
        device buffers, so nothing has to be committed afterwards: the ``KVcache``
        node writes ``[valid_length, valid_length + current_length)`` of its
        ``past_*`` input and attention reads that same buffer. Their ``present_*``
        outputs are a separate full-capacity copy whose rows beyond the valid
        length hold scratch values (NaN and +-3.4e38), so they must not be bound
        onto the ``past_*`` buffers: the additive mask cannot suppress a NaN and
        the scratch magnitudes overflow the FP16 attention MatMul.
        """
        valid_frames = int(mel.shape[-1])
        use_prefill = self.audio_cache_length == 0
        prefix = AUDIO_PREFIX_OVERLAP_FIRST if use_prefill else AUDIO_PREFIX_OVERLAP_LATER
        current = (valid_frames + 1) // 2 - (prefix + 1) // 2 - (AUDIO_SUFFIX_OVERLAP + 1) // 2
        if not 0 < current <= self.audio_query_capacity:
            raise RuntimeError(f"invalid streaming audio chunk: {valid_frames} frames -> {current} rows")
        if self.audio_cache_length + current >= self.audio_cache_capacity:
            logger.info(f"audio encoder cache full at {self.audio_cache_length}; resetting")
            self._zero_audio_cache()

        role = "audio_prefill" if use_prefill else "audio_decode"
        frames = self.audio_prefill_frames if use_prefill else self.audio_decode_frames
        if valid_frames > frames:
            raise RuntimeError(f"{role} accepts at most {frames} mel frames, got {valid_frames}")
        past = self.audio_cache_length
        mask = np.full(
            (1, 1, self.audio_query_capacity, self.audio_cache_capacity),
            np.finfo(np.float16).min,
            dtype=np.float16,
        )
        mask[..., : past + current] = 0
        feed = {
            "input_features": torch.nn.functional.pad(mel, (0, frames - valid_frames)),
            "valid_length": np.array([past], dtype=np.int32),
            "current_length": np.array([current], dtype=np.int32),
            "attention_mask": mask,
        }
        hidden = torch.from_numpy(self._run_engine(role, feed)[0])
        self.audio_cache_length = past + current

        # The graph pools in-graph; slice to the HF token count of the chunk.
        after_cnn = (valid_frames - 1) // 2 + 1
        tokens = (after_cnn - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1
        return hidden[0, :tokens].to(torch.float16)

    def feed_audio(self, waveform: np.ndarray) -> Optional[torch.Tensor]:
        """Buffer 1 s of 16 kHz audio and encode one chunk (``MiniCPMODuplex``).

        The first chunk is left-padded to 1035 ms; the mel processor consumes
        1030 ms (hop-aligned) of it and 1000 ms afterwards, carrying the rest.
        """
        self.audio_buffer = np.concatenate([self.audio_buffer, waveform.astype(np.float32)])
        if self.audio_chunk_idx == 0:
            required = int(AUDIO_FIRST_CHUNK_MS * SPEECH_TOKENIZER_SAMPLE_RATE / 1000)
            if len(self.audio_buffer) < required:
                pad = np.zeros(required - len(self.audio_buffer), dtype=np.float32)
                self.audio_buffer = np.concatenate([pad, self.audio_buffer])
        need = self.processor.get_streaming_chunk_size()
        if len(self.audio_buffer) < need:
            return None
        if self.audio_chunk_idx == 0:
            config = self.processor.get_streaming_config()
            consumed = int(config["effective_first_chunk_ms"] * SPEECH_TOKENIZER_SAMPLE_RATE / 1000)
        else:
            consumed = UNIT_SAMPLES
        batch = self.processor.process_audio_streaming(
            self.audio_buffer[:need], reset=False, return_batch_feature=True
        )
        self.audio_buffer = self.audio_buffer[consumed:]
        self.audio_chunk_idx += 1
        mel = batch["audio_features"]
        if mel.shape[-1] == 0:
            return None
        return self.run_audio_chunk(mel.to(torch.float16))

    def encode_audio_offline(self, waveform: np.ndarray) -> torch.Tensor:
        """Reproduce the official offline ``get_audio_embedding(chunk_length=1)``.

        ``MiniCPMODuplex.prepare`` encodes the reference voice offline: one mel
        over the whole clip (dynamic 8 dB log floor, clips split at 30 s) and a
        block-causal Whisper mask where every 50-frame chunk sees itself and the
        chunks before it. That is exactly what the chunked graphs compute with
        their KV cache, so the clip mel is cut into 100-frame chunks and each
        chunk gets 2 real mel frames of CNN context on either side (2 zero frames
        after the clip end). The CNN then sees the same neighbours as the offline
        convolution, and the token count matches the offline encoder.
        """
        extractor = self.processor.audio_processor
        extractor.set_spac_log_norm(dynamic_range_db=8.0)
        max_samples = 30 * SPEECH_TOKENIZER_SAMPLE_RATE
        embeds = []
        for start in range(0, len(waveform), max_samples):
            features = extractor(
                waveform[start : start + max_samples],
                sampling_rate=SPEECH_TOKENIZER_SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                return_attention_mask=True,
            )
            frames = int(features["attention_mask"].sum())
            mel = features["input_features"][:, :, :frames].to(torch.float16)
            mel = torch.nn.functional.pad(mel, (0, AUDIO_SUFFIX_OVERLAP))
            self._zero_audio_cache()
            core = AUDIO_CHUNK_MS // 10
            for chunk_start in range(0, frames, core):
                chunk_end = min(chunk_start + core, frames)
                prefix = 0 if chunk_start == 0 else AUDIO_PREFIX_OVERLAP_LATER
                chunk = mel[:, :, chunk_start - prefix : chunk_end + AUDIO_SUFFIX_OVERLAP]
                rows = (chunk_end - chunk_start + 1) // 2
                tokens = 0 if rows < AUDIO_POOL_STEP else (rows - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1
                chunk_embeds = self.run_audio_chunk(chunk)
                embeds.append(chunk_embeds[:tokens])
        return torch.cat(embeds, dim=0)

    # ─────────────────────────────── LLM session ──────────────────────────── #
    def _embed_ids(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids = torch.tensor(list(token_ids), dtype=torch.long)
        return torch.nn.functional.embedding(ids, self.token_embedding).unsqueeze(0)

    def _embed_text(self, text: str) -> torch.Tensor:
        return self._embed_ids(self.tokenizer.encode(text, add_special_tokens=False))

    def llm_append(self, inputs_embeds: torch.Tensor) -> np.ndarray:
        """Append ``inputs_embeds`` to the session KV cache; returns the last logits.

        Chunked prefill over the device KV cache; the cache is not reset, so each
        call continues at the current session length.
        """
        length = int(inputs_embeds.shape[1])
        if self.llm_length + length > self.llm_context_length:
            raise RuntimeError(
                f"session length {self.llm_length + length} exceeds LLM context {self.llm_context_length}"
            )
        logits = None
        with self._timed("llm_prefill", length):
            for start in range(0, length, self.prefill_chunk):
                end = min(start + self.prefill_chunk, length)
                valid = end - start
                chunk_embeds = torch.zeros((1, self.prefill_chunk, self.hidden_dims), dtype=torch.float16)
                chunk_embeds[:, :valid, :] = inputs_embeds[:, start:end, :]
                feed = {
                    "input_1": chunk_embeds,
                    "valid_length": np.array([self.llm_length], dtype=np.int32),
                    "current_length": np.array([valid], dtype=np.int32),
                }
                logits = self._run_engine("prefill", feed)[0]
                self.llm_length += valid
        return logits

    def llm_feed_token(self, token_id: int) -> Tuple[np.ndarray, torch.Tensor]:
        """Feed one token through the decode engine; returns (logits, hidden state)."""
        if self.llm_length + 1 > self.llm_context_length:
            raise RuntimeError(f"LLM KV cache full at length {self.llm_length}")
        feed = {
            "input_1": self.token_embedding[token_id].reshape(1, 1, -1),
            "valid_length": np.array([self.llm_length], dtype=np.int32),
            "current_length": np.array([1], dtype=np.int32),
        }
        with self._timed("llm_decode", 1):
            logits, hidden = self._run_engine("decode", feed, num_outputs=2)
        self.llm_length += 1
        return logits, torch.from_numpy(hidden).reshape(1, -1).to(torch.float16)

    def reset_llm_session(self) -> None:
        """Restart the logical session without uploading zeroes to every KV.

        Cache storage is initialized and bound once at construction. A new
        prefill starts at valid_length=0 and overwrites its valid prefix; old
        rows outside that prefix must remain masked by the compiled attention.
        Do not call this between units of a continuous duplex conversation.
        """
        self.llm_length = 0
        self.unit_end_pending = False

    def prepare(self, system_prompt: str, ref_embeds: Optional[torch.Tensor]) -> None:
        """Start a duplex session (``MiniCPMODuplex.prepare``).

        Prefills ``<|im_start|>system\n<prompt>`` and, with a reference voice,
        ``\n<|audio_start|>`` + its audio tokens + ``<|audio_end|>``, then
        ``<|im_end|>``. ``ref_embeds`` come from ``encode_audio_offline`` or the
        voice cache.
        """
        started = time.perf_counter()
        self.reset_llm_session()
        prefix = "<|im_start|>system\n" + system_prompt
        suffix = "<|im_end|>"
        if ref_embeds is not None:
            prefix += "\n<|audio_start|>"
            suffix = "<|audio_end|>" + suffix
        self.llm_append(self._embed_text(prefix))
        if ref_embeds is not None:
            self.llm_append(ref_embeds.to(torch.float16).unsqueeze(0))
        self.llm_append(self._embed_text(suffix))
        self.session_times["system_prefill"] = time.perf_counter() - started
        self.session_counts["system_prefill"] = self.llm_length
        # The user audio is one continuous stream for the whole session.
        self._reset_audio_stream()

        self.decode_history: List[int] = []
        self.current_turn_ended = True
        # Plan 1: no speaking unit has been produced in the current turn yet.
        self.turn_has_spoken = False
        self.unit_index = 0
        if self.generate_audio:
            self.tts_turn_open = False
            self._reset_tts()
            self._reset_token2wav()
        logger.info(f"Duplex prepare: {self.llm_length} system tokens")

    # ────────────────────────────── duplex units ──────────────────────────── #
    def encode_frame(self, image) -> torch.Tensor:
        """Visual tokens of one camera frame, laid out as ``MiniCPMODuplex`` feeds them.

        The source image is wrapped in ``<image>``/``</image>`` and every further
        HD slice in ``<slice>``/``</slice>``; each span holds 64 visual tokens.
        """
        processed = self.processor.process_image([image], max_slice_nums=self.args.max_slice_nums)
        vision = self.run_visual(processed["pixel_values"][0], processed["tgt_sizes"][0]).to(torch.float16)
        pieces = []
        for index in range(int(vision.shape[0])):
            start, end = (
                (self.image_start_token_id, self.image_end_token_id)
                if index == 0
                else (self.slice_start_token_id, self.slice_end_token_id)
            )
            pieces.extend([self._embed_ids([start]), vision[index : index + 1], self._embed_ids([end])])
        return torch.cat(pieces, dim=1)

    def streaming_prefill(
        self,
        audio_waveform: np.ndarray,
        frame_embeds: Optional[torch.Tensor] = None,
        text: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Prefill one unit: ``<unit>`` [+ frame] + audio tokens [+ text].

        Returns the logits after the audio, which start the unit's decoding. As
        in the official mixed mode, text fed after the audio does not update them.
        """
        with self._timed("audio_encoder"):
            audio_embeds = self.feed_audio(audio_waveform)
        self._mark("audio_done")
        if audio_embeds is None:
            return None
        # The previous unit's deferred ``</unit>`` (see ``streaming_generate``).
        ids = [self.unit_end_token_id, self.unit_token_id] if self.unit_end_pending else [self.unit_token_id]
        self.unit_end_pending = False
        pieces = [self._embed_ids(ids)]
        if frame_embeds is not None:
            pieces.append(frame_embeds)
        pieces.append(audio_embeds.unsqueeze(0))
        logits = self.llm_append(torch.cat(pieces, dim=1))
        if text:
            self.llm_append(self._embed_text(text))
        return logits

    def _duplex_decode(
        self, logits: np.ndarray, block_chunk_eos: bool = False, block_turn_eos: bool = False
    ) -> int:
        """Reproduce ``StreamDecoder.decode``.

        ``<|chunk_eos|>`` gets an independent first draw on the raw distribution;
        otherwise it is forbidden with the other blocked tokens, the repetition
        penalty divides the logits of recent tokens, and top-k/top-p sampling
        picks the token. ``block_chunk_eos`` (Plan 1) declines that independent
        first draw, and ``block_turn_eos`` forbids ``<|turn_eos|>`` in the
        fall-through path, so the turn's first speaking unit keeps producing
        spoken tokens instead of ending the chunk or the turn before the
        Token2Wav first-chunk floor is met. ``<|listen|>`` is handled by the
        caller (turned into ``<|tts_bos|>`` while the turn is open).
        """
        scores = torch.from_numpy(np.asarray(logits, dtype=np.float32)).reshape(1, -1).clone()
        sampling = self.args.decode_mode == "sampling"
        if sampling:
            first = int(torch.multinomial(torch.softmax(scores[0], dim=-1), 1, generator=self.text_generator))
        else:
            first = int(torch.argmax(scores[0]))
        if first == self.chunk_eos_token_id and not block_chunk_eos:
            return first

        scores[:, self.forbidden_token_ids] = -float("inf")
        if block_turn_eos:
            scores[:, self.turn_eos_token_id] = -float("inf")
        if DUPLEX_REPETITION_PENALTY != 1.0 and self.decode_history:
            recent = torch.tensor(sorted(set(self.decode_history[-DUPLEX_REPETITION_WINDOW:])), dtype=torch.long)
            scores[0, recent] /= DUPLEX_REPETITION_PENALTY
        if sampling:
            scores = scores[0] / DUPLEX_TEMPERATURE
            # Top-p only ever keeps top-k candidates, so it runs on those alone
            # instead of sorting the whole vocabulary; the kept tokens and their
            # probabilities are the same as filtering the full distribution.
            threshold = torch.topk(scores, min(DUPLEX_TOP_K, scores.shape[-1]))[0][-1]
            candidates = torch.nonzero(scores >= threshold).reshape(-1)
            ordered, order = torch.sort(scores[candidates], descending=True)
            remove = torch.cumsum(torch.softmax(ordered, dim=-1), dim=-1) > DUPLEX_TOP_P
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            kept = candidates[order[~remove]]
            # Draw over the full vocabulary, as the official sampler does, so a
            # given --seed consumes the generator identically and picks the
            # same tokens as the full-sort implementation.
            probs = torch.zeros_like(scores)
            probs[kept] = torch.softmax(scores[kept], dim=-1)
            token = int(torch.multinomial(probs, 1, generator=self.text_generator))
        else:
            token = int(torch.argmax(scores[0]))
        self.decode_history.append(token)
        return token

    def streaming_generate(
        self, logits: np.ndarray, force_listen: bool = False
    ) -> Tuple[bool, bool, List[Tuple[int, torch.Tensor]]]:
        """Decode one unit (``MiniCPMODuplex.streaming_generate``, LLM part).

        Returns ``(is_listen, end_of_turn, results)`` where ``results`` holds the
        spoken ``(token, hidden)`` pairs used as the TTS condition. The first
        decoded token (the speak/listen decision) is not part of it. Listening is
        not allowed while the model's turn is open: ``<|listen|>`` then becomes
        ``<|tts_bos|>``. ``force_listen`` feeds ``<|listen|>`` without sampling,
        as the official ``force_listen_count`` does.
        """
        results: List[Tuple[int, torch.Tensor]] = []
        is_listen = False
        end_of_turn = False
        slots = self.args.max_new_speak_tokens_per_chunk
        # Plan 1: a turn's first speaking unit keeps at least ``min_spoken`` spoken
        # tokens so its TTS chunk clears the Token2Wav first-chunk threshold
        # without silence padding, and at most ``max_spoken`` so holding its end
        # off does not let it run long and delay the TTS. ``first_speak`` is known
        # now because ``turn_has_spoken`` is set only after a speaking unit ends.
        # ``--legacy_first_unit`` turns all of this off (original behaviour).
        first_speak = not self.turn_has_spoken and not self.args.legacy_first_unit
        min_spoken = min(self.args.first_unit_min_spoken, max(0, slots - 2)) if first_speak else 0
        max_spoken = self.args.first_unit_max_spoken if first_speak else 0
        no_barge = self.args.first_unit_no_barge if first_speak else "off"
        self.last_unit_tokens: List[int] = []
        for step in range(slots):
            # End the unit at the last decode slot, or (first speaking unit) once
            # it reaches the spoken-token cap, with <|chunk_eos|>.
            cap_reached = max_spoken > 0 and len(results) >= max_spoken
            if step == slots - 1 or cap_reached:
                self.llm_feed_token(self.chunk_eos_token_id)
                self.last_unit_tokens.append(self.chunk_eos_token_id)
                break
            if force_listen:
                token = self.listen_token_id
            else:
                # Below the first-unit floor, hold off <|chunk_eos|> (its draw
                # would otherwise end the chunk) so the unit keeps producing text.
                below_floor = min_spoken > 0 and step >= 1 and len(results) < min_spoken
                # Blocking <|chunk_eos|> alone pushes the model to <|turn_eos|>
                # (which would truncate the reply on its first spoken unit), so a
                # turn's first speaking unit also blocks <|turn_eos|>: for the
                # whole unit ("unit", fixes the truncation and defers barge-in to
                # a later unit) or only until the floor is met ("floor").
                if no_barge == "unit":
                    block_turn_eos = step >= 1 and not end_of_turn
                elif no_barge == "floor":
                    block_turn_eos = below_floor
                else:
                    block_turn_eos = False
                with self._timed("llm_sampling"):
                    token = self._duplex_decode(
                        logits, block_chunk_eos=below_floor, block_turn_eos=block_turn_eos
                    )
                if token == self.listen_token_id and not self.current_turn_ended:
                    token = self.tts_bos_token_id
            self.last_unit_tokens.append(token)
            is_listen = token == self.listen_token_id
            # Step 0 is the speak/listen decision; later tokens are spoken text.
            if step != 0 and token not in self.chunk_terminator_ids and token != self.turn_eos_token_id:
                self._mark("first_text")
            if token in self.chunk_terminator_ids:
                logits, _ = self.llm_feed_token(token)
                break
            self.current_turn_ended = False
            logits, hidden = self.llm_feed_token(token)
            end_of_turn = token == self.turn_eos_token_id
            if end_of_turn:
                self.current_turn_ended = True
            if step != 0:
                results.append((token, hidden))
        # Track whether the current turn has produced a speaking unit: a new turn
        # (after <|turn_eos|>) must apply the first-unit spoken floor again.
        if end_of_turn:
            self.turn_has_spoken = False
        elif not is_listen:
            self.turn_has_spoken = True
        # Official ``streaming_generate`` prefills ``</unit>`` here and discards
        # its logits. It joins the next unit's prefill instead: the KV holds
        # the same tokens at the same positions, and one prefill call per unit
        # leaves the first-audio path.
        self.unit_end_pending = True
        return is_listen, end_of_turn, results

    # ───────────────────────────── streaming TTS ──────────────────────────── #
    def _reset_tts(self) -> None:
        self._reset_decoder_cache("tts_prefill")
        self.tts_length = 0
        # Whether the last code chunk ended at EOS (see ``_generate_code_chunk``).
        self.tts_chunk_ended = False
        # Spoken tokens of a character whose UTF-8 bytes continue in the next unit.
        self.tts_pending: List[Tuple[int, torch.Tensor]] = []
        # (embeds, semantic, mask) of the last chunks in the cache: condition
        # followed by the codes fed back, as the cache holds them.
        self.tts_history: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        # Restart the cache before the next chunk (set at a pause punctuation).
        self.tts_restart_pending = False

    def _restart_tts_cache(self, reserve: int) -> None:
        """Restart the TTS cache mid-turn, keeping the turn's last chunks.

        The TTS speaks behind the text: a chunk's last words are often voiced by
        the codes of the next chunk, from the condition still in the cache.
        Dropping the cache would drop those words, so the last chunks are
        prefilled again, their codes as inputs (what decode fed back), and the
        next chunk continues right after them. Pending byte fragments and held
        text stay.
        """
        history = self.tts_history[-TTS_RESTART_HISTORY_CHUNKS:]
        while history and sum(int(item[0].shape[1]) for item in history) + reserve > self.tts_context_length:
            history = history[1:]
        pending = self.tts_pending
        self._reset_tts()
        self.tts_pending = pending
        for embeds, semantic, mask in history:
            self._tts_prefill(embeds, semantic, mask)
            self.tts_history.append((embeds, semantic, mask))
        logger.info(f"TTS cache {self.tts_context_length} full; resetting")

    def _pause_cut(self, spoken: Sequence[Tuple[int, torch.Tensor]]) -> Optional[int]:
        """Index right after the last token of ``spoken`` ending in a pause punctuation."""
        for index in range(len(spoken) - 1, -1, -1):
            text = self.tokenizer.decode([spoken[index][0]]).rstrip()
            if text and text[-1] in TTS_PAUSE_PUNCTUATION:
                return index + 1
        return None

    def _tts_prefill(
        self, inputs_embeds: torch.Tensor, semantic: torch.Tensor, semantic_mask: torch.Tensor
    ) -> np.ndarray:
        """Append one condition chunk to the TTS KV cache; returns the last logits."""
        chunk = self.tts_prefill_chunk
        length = int(inputs_embeds.shape[1])
        if self.tts_length + length > self.tts_context_length:
            raise RuntimeError(f"TTS cache capacity {self.tts_context_length} exhausted")
        logits = None
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            valid = end - start
            pad = chunk - valid
            feed = {
                "input_1": torch.nn.functional.pad(inputs_embeds[:, start:end, :], (0, 0, 0, pad)),
                "valid_length": np.array([self.tts_length], dtype=np.int32),
                "current_length": np.array([valid], dtype=np.int32),
                "attention_mask": self._tts_attention_mask(self.tts_length, valid, chunk),
                "semantic_hidden_states": torch.nn.functional.pad(semantic[:, start:end, :], (0, 0, 0, pad)),
                "semantic_mask": torch.nn.functional.pad(semantic_mask[:, start:end, :], (0, 0, 0, pad)),
            }
            logits = self._run_engine("tts_prefill", feed)[0]
            self.tts_length += valid
        return logits

    def _tts_decode(self, code: int) -> np.ndarray:
        if self.tts_length + 1 > self.tts_context_length:
            raise RuntimeError(f"TTS cache capacity {self.tts_context_length} exhausted")
        feed = {
            "input_1": self.tts_code_embedding[code].reshape(1, 1, -1),
            "valid_length": np.array([self.tts_length], dtype=np.int32),
            "current_length": np.array([1], dtype=np.int32),
            "attention_mask": self._tts_attention_mask(self.tts_length, 1, 1),
            "semantic_hidden_states": torch.zeros((1, 1, self.tts_semantic_size), dtype=torch.float16),
            "semantic_mask": torch.zeros((1, 1, 1), dtype=torch.float16),
        }
        logits = self._run_engine("tts_decode", feed)[0]
        self.tts_length += 1
        return logits

    def _sample_unit_code(self, logits: np.ndarray, previous: Sequence[int], block_eos: bool) -> int:
        """``MiniCPMTTS.generate_chunk`` sampling: temperature, the repetition
        penalty over the unit's last 16 codes (no top-k/top-p), EOS blocking
        below ``min_new_tokens``, then multinomial."""
        scores = torch.from_numpy(np.asarray(logits, dtype=np.float32)).reshape(-1).clone()
        scores /= TTS_TEMPERATURE
        if previous:
            window = torch.tensor(list(previous[-TTS_REPETITION_WINDOW:]), dtype=torch.long)
            frequency = torch.bincount(window, minlength=scores.shape[0]).to(scores.dtype)
            alpha = torch.pow(torch.tensor(TTS_REPETITION_PENALTY), frequency)
            scores = torch.where(scores < 0, scores * alpha, scores / alpha)
        if block_eos:
            scores[TTS_EOS_CODE] = -float("inf")
        return int(torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=self.code_generator).item())

    def generate_unit_codes(
        self, results: Sequence[Tuple[int, torch.Tensor]], end_of_turn: bool
    ) -> Tuple[List[int], bool]:
        """Sample the unit's audio codes; returns ``(codes, force_flush)``.

        The condition is ``emb_text(tokens)`` with the unit's hidden states as the
        semantic input (projection and L2 norm are baked into the engine), then
        ``audio_bos``. Up to 26 codes are sampled and the last one is dropped, so a
        mid-turn unit always yields 25 codes (1 s). The first unit of a turn and
        the turn's last unit may stop early at EOS; the first also forces flush.

        Near a full TTS cache the restart is aligned to a pause punctuation: the
        text after the unit's last one is held, this unit speaks up to the
        punctuation (its 25 codes also let the TTS catch up), and the next unit
        restarts the cache, so the restart pause falls where the text pauses.
        """
        turn_start = not self.tts_turn_open
        self.tts_turn_open = not end_of_turn
        max_codes = TTS_UNIT_CODES + 1
        if turn_start:
            self._reset_tts()
            # Spoken characters fed to the TTS and codes it spoke in this turn.
            self.turn_tts_chars = 0
            self.turn_tts_codes = 0
            self.tts_drain_capped = False
            self.tts_drained_codes = 0
        elif self.tts_restart_pending:
            self._restart_tts_cache(0)
        # Byte-fragment characters are merged first (see merge_tts_byte_tokens);
        # a character split across units is held until its last byte arrives,
        # and flushed as it is when the turn ends.
        spoken = self.tts_pending + list(results)
        held: List[Tuple[int, torch.Tensor]] = []
        window = int(self.tts_context_length * TTS_PAUSE_RESTART_WINDOW)
        if not end_of_turn and self.tts_length + window > self.tts_context_length:
            cut = self._pause_cut(spoken)
            if cut is not None:
                spoken, held = spoken[:cut], spoken[cut:]
                self.tts_restart_pending = True
        merged_ids, positions, consumed = merge_tts_byte_tokens(
            self.tokenizer, [token for token, _ in spoken], hold_incomplete_tail=not end_of_turn
        )
        self.tts_pending = spoken[consumed:] + held
        self.turn_tts_chars += self._spoken_chars(merged_ids)
        token_ids = merged_ids + [TTS_AUDIO_BOS_TOKEN_ID]
        inputs_embeds = torch.nn.functional.embedding(
            torch.tensor(token_ids, dtype=torch.long), self.tts_text_embedding
        ).unsqueeze(0)
        semantic = torch.zeros((1, len(token_ids), self.tts_semantic_size), dtype=torch.float16)
        if merged_ids:
            semantic[0, : len(merged_ids)] = torch.cat([spoken[index][1] for index in positions], dim=0)
        semantic_mask = torch.zeros((1, len(token_ids), 1), dtype=torch.float16)
        semantic_mask[:, : len(merged_ids), :] = 1

        min_codes = 0 if (end_of_turn or turn_start) else max_codes
        codes = self._generate_code_chunk(inputs_embeds, semantic, semantic_mask, max_codes, min_codes)
        self.turn_tts_codes += len(codes)
        if end_of_turn and not self.tts_chunk_ended:
            owed = self.turn_tts_chars * TTS_DRAIN_CODES_PER_CHAR - self.turn_tts_codes
            codes.extend(self._drain_turn_codes(max(0, math.ceil(owed)) + TTS_DRAIN_MARGIN_CODES))
        return codes, turn_start

    def _trim_drained_tail(self, waveform: np.ndarray) -> np.ndarray:
        """Cut a turn's last waveform at the first long silence inside its drained tail.

        The drained codes are the waveform's tail (one code is
        ``FLOW_UP_RATE * TOKEN2WAV_HOP_LENGTH`` samples). A silence of
        ``TTS_DRAIN_GAP_MS`` there followed by more sound means the speech ended
        and the TTS went on babbling; the tail is cut after the silence starts
        and faded, so the drain cap only has to bound the worst case.
        """
        samples_per_code = FLOW_UP_RATE * TOKEN2WAV_HOP_LENGTH
        window = TOKEN2WAV_SAMPLE_RATE * 20 // 1000
        start = max(0, waveform.size - self.tts_drained_codes * samples_per_code - window * 5)
        tail = waveform[start:].astype(np.float32)
        frames = tail.size // window
        if frames < 2:
            return waveform
        rms = np.sqrt(np.mean(tail[: frames * window].reshape(frames, window) ** 2, axis=1))
        need = TTS_DRAIN_GAP_MS * TOKEN2WAV_SAMPLE_RATE // 1000 // window
        run = 0
        for index, quiet in enumerate(rms < 0.01):
            if quiet:
                run += 1
                continue
            if run >= need and index - run > 0:
                cut = start + (index - run) * window + TTS_DRAIN_KEEP_MS * TOKEN2WAV_SAMPLE_RATE // 1000
                logger.info(
                    f"  TTS drain tail cut at a {run * 20} ms silence "
                    f"({(waveform.size - cut) / TOKEN2WAV_SAMPLE_RATE:.2f}s dropped)"
                )
                trimmed = waveform[:cut].copy()
                fade = min(trimmed.size, TOKEN2WAV_SAMPLE_RATE * TTS_DRAIN_FADE_MS // 1000)
                trimmed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                return trimmed
            run = 0
        return waveform

    def _spoken_chars(self, token_ids: Sequence[int]) -> int:
        """Spoken characters of TTS text tokens (CJK characters, word pieces, punctuation)."""
        text = self.tokenizer.decode(list(token_ids), skip_special_tokens=True)
        return sum(1 for ch in text if not ch.isspace())

    def _generate_code_chunk(
        self,
        inputs_embeds: torch.Tensor,
        semantic: torch.Tensor,
        semantic_mask: torch.Tensor,
        max_codes: int,
        min_codes: int,
    ) -> List[int]:
        """Prefill one TTS condition and sample up to ``max_codes`` codes (``generate_chunk``).

        ``tts_chunk_ended`` records whether the TTS ended the chunk early with
        EOS. An EOS drawn in the last iteration does not count: its code is
        dropped either way, and the TTS draws EOS there in nearly every chunk
        (probability ~0.9 mid-turn too), so it only marks the end of the 1 s chunk.
        """
        reserve = int(inputs_embeds.shape[1]) + max_codes
        if self.tts_length + reserve > self.tts_context_length:
            self._restart_tts_cache(reserve)
        logits = self._tts_prefill(inputs_embeds, semantic, semantic_mask)
        sampled: List[int] = []
        kept = 0
        self.tts_chunk_ended = False
        for step in range(max_codes):
            if step > 0:
                logits = self._tts_decode(sampled[step - 1])
            kept = step
            code = self._sample_unit_code(logits, sampled, block_eos=step < min_codes)
            if code == TTS_EOS_CODE:
                self.tts_chunk_ended = step < max_codes - 1
                break
            sampled.append(code)
        # ``generate_chunk`` returns ``new_tokens[:, :t]``: every returned code has
        # been fed back, the code sampled in the last iteration is dropped.
        codes = sampled[:kept]
        code_embeds = self.tts_code_embedding[torch.tensor(codes, dtype=torch.long)].unsqueeze(0)
        self.tts_history.append((
            torch.cat((inputs_embeds, code_embeds.to(inputs_embeds.dtype)), dim=1),
            torch.nn.functional.pad(semantic, (0, 0, 0, len(codes))),
            torch.nn.functional.pad(semantic_mask, (0, 0, 0, len(codes))),
        ))
        del self.tts_history[:-TTS_RESTART_HISTORY_CHUNKS]
        return codes

    def _drain_turn_codes(self, limit: int) -> List[int]:
        """Let the TTS finish the text of a closing turn.

        The LLM can emit its last words and ``<|turn_eos|>`` in one unit, while
        the TTS speaks at most 1 s per unit, so the closing unit may end with text
        not yet spoken; the official duplex loop would drop it with the TTS state.
        As long as the previous chunk did not end at EOS, run further chunks
        with an empty condition (``audio_bos`` only, as an official unit without
        text), and stop at the TTS's EOS. Once the text is spoken that condition
        gives the TTS nothing to say and EOS becomes unlikely, so ``limit`` caps
        the drained codes at the estimated unspoken text plus a margin.
        """
        bos = torch.nn.functional.embedding(
            torch.tensor([TTS_AUDIO_BOS_TOKEN_ID], dtype=torch.long), self.tts_text_embedding
        ).unsqueeze(0)
        semantic = torch.zeros((1, 1, self.tts_semantic_size), dtype=torch.float16)
        mask = torch.zeros((1, 1, 1), dtype=torch.float16)
        drained: List[int] = []
        for _ in range(TTS_MAX_DRAIN_CHUNKS):
            if len(drained) >= limit:
                break
            drained.extend(self._generate_code_chunk(bos, semantic, mask, TTS_UNIT_CODES + 1, 0))
            if self.tts_chunk_ended:
                break
        if len(drained) > limit:
            logger.info(f"  TTS drain capped at {limit} of {len(drained)} codes")
            drained = drained[:limit]
            self.tts_drain_capped = True
        self.tts_drained_codes = len(drained)
        if drained:
            logger.info(f"  TTS drained {len(drained)} codes after <|turn_eos|>")
        return drained

    # ─────────────────────────── streaming Token2Wav ──────────────────────── #
    def _init_token2wav_host(self, voice_audio: str, voice_cache: Optional[Dict[str, Any]]) -> None:
        """Set up the voice prompt and its streaming base cache once per session."""
        started = time.perf_counter()
        if voice_cache is not None:
            self.speaker_embedding = voice_cache["speaker_embedding"].to(torch.float16)
            self.prompt_mel_frames = int(voice_cache["prompt_mel_frames"])
            self.pre_lookahead = int(voice_cache["pre_lookahead"])
            self.conformer_base_layers = int(voice_cache["conformer_base_layers"])
            self.token2wav_base = {name: value.numpy() for name, value in voice_cache["token2wav_base"].items()}
            self.voice_prompt_source = "cache"
        else:
            self._compute_token2wav_prompt(voice_audio)
            self.voice_prompt_source = "computed"
        if self.prompt_mel_frames + STREAM_RECENT_MEL_FRAMES > min(self.conformer_capacity, self.estimator_capacity):
            raise RuntimeError(
                f"voice prompt uses {self.prompt_mel_frames} mel frames; the streaming Token2Wav cache holds "
                f"{self.conformer_capacity - STREAM_RECENT_MEL_FRAMES}; use a shorter voice audio"
            )
        self._init_flow_device_cache()
        self.session_times["voice_prompt"] = time.perf_counter() - started
        logger.info(
            f"Token2Wav voice prompt ({self.voice_prompt_source}): {self.prompt_mel_frames} mel frames "
            f"in {self.session_times['voice_prompt']:.2f}s"
        )

    def _compute_token2wav_prompt(self, voice_audio: str) -> None:
        """Run the voice prompt engines and build the streaming base cache.

        Reproduces ``Token2wav.set_stream_cache`` / ``flow.setup_cache`` with the
        Flow prompt graphs: the prompt tokens plus three silence look-ahead tokens
        run the prompt Conformer once, then the prompt estimator runs the 10 CFM
        steps over the prompt mel, and every step's CNN/attention cache becomes one
        bank of the base cache that each turn restarts from.
        """
        prompt_tokens, speaker_embedding, prompt_mel = self.prepare_voice_prompt(voice_audio)
        self.speaker_embedding = speaker_embedding.to(torch.float16)
        token_count = int(prompt_tokens.shape[1]) + self.pre_lookahead
        mel_frames = int(prompt_mel.shape[1])
        self.prompt_mel_frames = mel_frames
        if token_count > self.prompt_token_capacity or mel_frames > self.prompt_mel_capacity:
            raise RuntimeError(
                f"voice prompt {token_count} tokens / {mel_frames} mel frames exceeds the Flow prompt "
                f"graphs ({self.prompt_token_capacity} / {self.prompt_mel_capacity}); use a shorter voice audio"
            )

        tokens = np.full((1, self.prompt_token_capacity), STREAM_SILENCE_TOKEN, dtype=np.int32)
        tokens[0, : int(prompt_tokens.shape[1])] = prompt_tokens.numpy()[0]
        mu, spks, conformer_cnn, base_att, up_att, valid = self._run_engine(
            "token2wav_flow_frontend_prompt",
            {
                "tokens": tokens,
                "token_valid_length": np.array([token_count], dtype=np.int32),
                "embedding": self.speaker_embedding,
            },
            num_outputs=6,
        )
        if int(valid.reshape(-1)[0]) != mel_frames:
            raise RuntimeError(f"Flow prompt frontend returned {int(valid.reshape(-1)[0])} mel frames, expected {mel_frames}")
        # Base layers run at half rate: their cache is stored twice along the frame axis.
        base_frames = token_count - self.pre_lookahead
        conformer_att = np.concatenate(
            (np.tile(base_att[:, :, :, :base_frames], (1, 1, 1, FLOW_UP_RATE, 1)), up_att[:, :, :, :mel_frames]),
            axis=0,
        )

        capacity = self.prompt_mel_capacity
        mu_t = torch.from_numpy(mu).float()
        spks_t = torch.from_numpy(spks).float()
        mu_cfg = torch.cat((mu_t, torch.zeros_like(mu_t)), dim=0)
        spks_cfg = torch.cat((spks_t, torch.zeros_like(spks_t)), dim=0)
        cond = torch.nn.functional.pad(prompt_mel.float().transpose(1, 2), (0, capacity - mel_frames))
        cond_cfg = torch.cat((cond, torch.zeros_like(cond)), dim=0)
        x = torch.nn.functional.pad(self.flow_noise[:, :, :mel_frames], (0, capacity - mel_frames))
        t_span = 1 - torch.cos(torch.linspace(0, 1, CFM_TIMESTEPS + 1) * 0.5 * torch.pi)
        estimator_cnn, estimator_att = [], []
        for step in range(CFM_TIMESTEPS):
            derivative, cnn, att = self._run_engine(
                "token2wav_flow_decoder_prompt",
                {
                    "x_cfg": torch.cat((x, x), dim=0),
                    "mu_cfg": mu_cfg,
                    "t_cfg": t_span[step].repeat(2),
                    "spks_cfg": spks_cfg,
                    "cond_cfg": cond_cfg,
                    "current_frame_valid_length": np.array([mel_frames], dtype=np.int32),
                },
                num_outputs=3,
            )
            conditional, unconditional = torch.from_numpy(derivative).float().chunk(2, dim=0)
            x = x + (t_span[step + 1] - t_span[step]) * (
                (1.0 + CFM_CFG_RATE) * conditional - CFM_CFG_RATE * unconditional
            )
            estimator_cnn.append(cnn)
            estimator_att.append(att[:, :, :, :mel_frames])
        self.token2wav_base = {
            "conformer_cnn": conformer_cnn.astype(np.float16),
            "conformer_att": conformer_att.astype(np.float16),
            "estimator_cnn": np.stack(estimator_cnn).astype(np.float16),
            "estimator_att": np.stack(estimator_att).astype(np.float16),
        }

    def export_voice_cache(self, key: Dict[str, Any], voice_audio: str, audio_embeds: torch.Tensor) -> Dict[str, Any]:
        """Everything the ref audio pipeline produces, for ``--save_ref_audio_cache``."""
        return {
            "key": key,
            "voice_audio": os.path.basename(voice_audio),
            "audio_embeds": audio_embeds.to(torch.float16).contiguous(),
            "speaker_embedding": self.speaker_embedding.contiguous(),
            "prompt_mel_frames": self.prompt_mel_frames,
            "pre_lookahead": self.pre_lookahead,
            "conformer_base_layers": self.conformer_base_layers,
            "token2wav_base": {name: torch.from_numpy(value) for name, value in self.token2wav_base.items()},
        }

    def _init_flow_device_cache(self) -> None:
        """Put the streaming Flow attention caches on the device, once per session.

        The frontend / estimator graphs write the current chunk into their
        ``past_*_att_cache`` input in place (right-aligned, prompt + recent-tail
        truncation done in the graph), so after this the large attention caches
        never travel to the host. The Conformer cache is the frontend's own input
        buffer; the estimator gets one device bank per CFM timestep, bound to its
        cache input before each step. Device copies of the prompt base cache let
        a new turn restart with device-to-device copies only.
        """
        base = self.token2wav_base
        frontend = self.engines["token2wav_flow_frontend_frontend"]
        estimator = self.engines["token2wav_flow_decoder_estimator"]
        conformer_info = self.input_infos["token2wav_flow_frontend_frontend"]["past_conformer_att_cache"]
        estimator_info = self.input_infos["token2wav_flow_decoder_estimator"]["past_estimator_att_cache"]

        self.conformer_att_device = frontend.get_dev_input("past_conformer_att_cache")
        self.conformer_att_base = self.conformer_att_device.clone(False)
        packed = pack_conformer_cache(base["conformer_att"], self.conformer_capacity, self.conformer_base_layers)
        upload_to_device(packed, conformer_info, self.conformer_att_base)

        estimator_owner = estimator.get_dev_input("past_estimator_att_cache")
        prompt_frames = int(base["estimator_att"].shape[4])
        self.estimator_att_banks = [estimator_owner.clone(False) for _ in range(CFM_TIMESTEPS)]
        self.estimator_att_base = [estimator_owner.clone(False) for _ in range(CFM_TIMESTEPS)]
        for step, target in enumerate(self.estimator_att_base):
            bank = _right_align(base["estimator_att"][step], prompt_frames, self.estimator_capacity, axis=3)
            upload_to_device(bank, estimator_info, target)

    def _reset_token2wav(self) -> None:
        """Restore the prompt base cache for a new turn (``_reset_token2wav_for_new_turn``)."""
        base = self.token2wav_base
        self.conformer_att_base.copy_to(self.conformer_att_device)
        for source, target in zip(self.estimator_att_base, self.estimator_att_banks):
            source.copy_to(target)
        self.t2w = Token2WavStreamState(
            conformer_cnn=base["conformer_cnn"].copy(),
            conformer_valid=int(base["conformer_att"].shape[3]),
            estimator_cnn=base["estimator_cnn"].copy(),
            estimator_valid=int(base["estimator_att"].shape[4]),
        )
        self.token2wav_buffer = [STREAM_SILENCE_TOKEN] * STREAM_PREFIX_SILENCE_TOKENS
        self._reset_lead_silence()

    def _reset_lead_silence(self) -> None:
        """Per-turn state of the lead-silence trim (see ``_trim_lead_silence``).

        Artificial silence codes (prefix + first-chunk pad) still at the buffer
        head, those emitted by a Token2Wav chunk (to cut), those whose chunk was
        skipped, the pad count, samples already cut, the HiFT first-chunk zeros
        ahead of code 0 (``None`` until a chunk runs) and the silence codes the
        TTS sampled first (diagnostic only, never cut).
        """
        self.lead_artificial_codes = STREAM_PREFIX_SILENCE_TOKENS
        self.lead_cut_codes = 0
        self.lead_skipped_codes = 0
        self.lead_pad_codes = 0
        self.lead_dropped_samples = 0
        self.lead_base_samples: Optional[int] = None
        self.lead_tts_silence_codes = 0
        self.lead_tts_counting = True

    def _trim_lead_silence(self, waveform: np.ndarray) -> np.ndarray:
        """Cut the artificial silence ahead of a turn's first TTS code, by code position.

        Token2Wav lays the codes its chunks emit on a fixed grid: the ``k``-th
        emitted code covers samples ``[base + k * 960, base + (k + 1) * 960)``
        of the turn's audio (2 mel frames x 480 hop). Only three parts are
        artificial silence and cut:

        - ``base``: the ``hift_source_cache`` (8 mel frames, 160 ms) of zeros the
          turn's first HiFT run returns ahead of its speech, or 0 when that run
          is also the turn's last chunk (it holds no tail back);
        - the ``STREAM_PREFIX_SILENCE_TOKENS`` look-ahead prefix (3 codes);
        - the 1 to 4 silence codes ``unit_waveform`` pads onto a first chunk
          shorter than ``pre_lookahead + 5`` codes.

        A chunk whose emitted codes are all artificial is not run at all
        (``unit_waveform`` drops them from the buffer), so ``base`` and the
        remaining artificial codes are cut from the first chunk that does run;
        ``_lead_emit`` counts them as each chunk runs. When
        the cut outruns the waveform (the HiFT tail lags the emitted codes) the
        rest is cut from the next unit. Silence codes sampled by the TTS are
        speech content and are never cut.
        """
        samples_per_code = FLOW_UP_RATE * TOKEN2WAV_HOP_LENGTH
        base = self.lead_base_samples or 0
        target = base + self.lead_cut_codes * samples_per_code
        if self.lead_dropped_samples >= target:
            return waveform
        drop = min(target - self.lead_dropped_samples, waveform.size)
        self.lead_dropped_samples += drop
        if self.lead_dropped_samples < target:
            logger.info(
                f"  Lead silence: cut the whole {drop / TOKEN2WAV_SAMPLE_RATE * 1000:.0f} ms waveform, "
                f"{(target - self.lead_dropped_samples) / TOKEN2WAV_SAMPLE_RATE * 1000:.0f} ms left for the next unit"
            )
        else:
            logger.info(
                f"  Lead silence: cut {target / TOKEN2WAV_SAMPLE_RATE * 1000:.0f} ms = HiFT pad "
                f"{base * 1000 // TOKEN2WAV_SAMPLE_RATE} ms + {self.lead_cut_codes} artificial codes "
                f"({STREAM_PREFIX_SILENCE_TOKENS} prefix + {self.lead_pad_codes} pad - "
                f"{self.lead_skipped_codes} skipped unrun); TTS sampled {self.lead_tts_silence_codes} "
                f"leading silence codes (kept)"
            )
        return waveform[drop:]

    def _lead_emit(self, emit: int) -> None:
        """A Token2Wav chunk runs and emits ``emit`` codes from the buffer head."""
        cut = min(self.lead_artificial_codes, emit)
        self.lead_artificial_codes -= cut
        self.lead_cut_codes += cut

    def _skip_lead_chunk(self, emit: int) -> bool:
        """Drop a chunk whose ``emit`` emitted codes are all artificial silence.

        Such a chunk would only produce silence, so its Flow/HiFT run is
        skipped and its codes leave the buffer; HiFT stays on its first chunk.
        """
        if not self.args.trim_lead_silence or emit > self.lead_artificial_codes:
            return False
        self.lead_artificial_codes -= emit
        self.lead_skipped_codes += emit
        self.token2wav_buffer = self.token2wav_buffer[emit:]
        logger.info(f"  Lead silence: skipped a Token2Wav chunk of {emit} artificial silence codes")
        return True

    def _next_cache_valid(self, past_valid: int, frames: int, capacity: int) -> int:
        """Valid length after the graph wrote ``frames`` more: prompt + recent tail once full."""
        total = past_valid + frames
        return total if total <= capacity else self.prompt_mel_frames + STREAM_RECENT_MEL_FRAMES

    def run_stream_flow(self, tokens: Sequence[int], last_chunk: bool) -> np.ndarray:
        """Token chunk -> mel ``[1, 80, frames]`` through the streaming Flow engines."""
        state = self.t2w
        count = len(tokens)
        token_feed = np.full((1, self.flow_chunk_tokens), STREAM_SILENCE_TOKEN, dtype=np.int32)
        token_feed[0, :count] = tokens
        past_valid = state.conformer_valid
        feed = {
            "tokens": token_feed,
            "token_valid_length": np.array([count], dtype=np.int32),
            "last_chunk": np.array([int(last_chunk)], dtype=np.int32),
            "embedding": self.speaker_embedding,
            "past_conformer_cnn_cache": state.conformer_cnn,
            "conformer_cache_valid_length": np.array([past_valid], dtype=np.int32),
            "prompt_cache_valid_length": np.array([self.prompt_mel_frames], dtype=np.int32),
        }
        # The attention cache is the frontend's own device input, updated in place.
        mu, spks, present_cnn, _, present_valid = self._run_engine(
            "token2wav_flow_frontend_frontend", feed, num_outputs=5
        )
        frames = (count if last_chunk else count - self.pre_lookahead) * FLOW_UP_RATE
        if frames <= 0 or int(present_valid.reshape(-1)[0]) != past_valid + frames:
            raise RuntimeError(
                f"Flow frontend length mismatch: graph={int(present_valid.reshape(-1)[0])}, "
                f"expected={past_valid + frames}"
            )
        state.conformer_cnn = present_cnn
        state.conformer_valid = self._next_cache_valid(past_valid, frames, self.conformer_capacity)
        return self.run_stream_cfm(mu[:, :, :frames], spks, frames)

    def run_stream_cfm(self, mu: np.ndarray, spks: np.ndarray, frames: int) -> np.ndarray:
        """Cached CFM solve (``solve_euler_chunk``): one estimator run per timestep.

        Each timestep owns one CNN cache and one device attention bank. The bank
        is bound to the estimator's cache input and the graph appends the
        current frames to it in place (official ``[current, past]`` order).
        """
        state = self.t2w
        capacity = self.estimator_frame_capacity
        past_valid = state.estimator_valid
        estimator = self.engines["token2wav_flow_decoder_estimator"]
        noise = self.flow_noise[:, :, past_valid : past_valid + frames]
        x = torch.nn.functional.pad(noise, (0, capacity - frames))
        mu_pad = torch.nn.functional.pad(torch.from_numpy(mu).float(), (0, capacity - frames))
        spks = torch.from_numpy(spks).float()
        mu_cfg = torch.cat((mu_pad, torch.zeros_like(mu_pad)), dim=0)
        spks_cfg = torch.cat((spks, torch.zeros_like(spks)), dim=0)
        cond_cfg = torch.zeros_like(mu_cfg)
        t_span = torch.linspace(0, 1, CFM_TIMESTEPS + 1, dtype=torch.float32)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        t, dt = t_span[0].reshape(1), t_span[1] - t_span[0]

        new_cnn = []
        for step in range(CFM_TIMESTEPS):
            feed = {
                "x_cfg": torch.cat((x, x), dim=0),
                "mu_cfg": mu_cfg,
                "t_cfg": t.repeat(2),
                "spks_cfg": spks_cfg,
                "cond_cfg": cond_cfg,
                "past_estimator_cnn_cache": state.estimator_cnn[step],
                "past_cache_valid_length": np.array([past_valid], dtype=np.int32),
                "current_frame_valid_length": np.array([frames], dtype=np.int32),
                "prompt_cache_valid_length": np.array([self.prompt_mel_frames], dtype=np.int32),
            }
            estimator.set_input("past_estimator_att_cache", self.estimator_att_banks[step])
            derivative, present_cnn = self._run_engine("token2wav_flow_decoder_estimator", feed, num_outputs=2)
            new_cnn.append(present_cnn)
            conditional, unconditional = torch.from_numpy(derivative).float().chunk(2, dim=0)
            x = x + dt * ((1.0 + CFM_CFG_RATE) * conditional - CFM_CFG_RATE * unconditional)
            t = t + dt
            if step + 1 < CFM_TIMESTEPS:
                dt = t_span[step + 2] - t
        state.estimator_cnn = np.stack(new_cnn)
        state.estimator_valid = self._next_cache_valid(past_valid, frames, self.estimator_capacity)
        return x[:, :, :frames].numpy()

    def run_stream_hift(self, mel: np.ndarray, last_chunk: bool) -> np.ndarray:
        """Mel chunk -> waveform through streaming HiFT (``Token2wav.stream``).

        part1 prepends the cached mel tail and predicts F0; the host generates
        the sine source in FP32 (as demo.py does, which avoids the tremolo of an
        in-graph source) and writes the cached source over its head so the phase
        continues across chunks. The waveform head is cross-faded with the
        previous tail, and the new tail is held back unless this is the last chunk.
        """
        state = self.t2w
        past_mel = state.hift_mel.shape[2]
        past_source = state.hift_source.shape[2]
        frames = int(mel.shape[2])
        if frames > self.hift_frame_capacity:
            raise RuntimeError(f"HiFT mel length {frames} exceeds capacity {self.hift_frame_capacity}")
        feed = {
            "speech_feat": np.pad(mel, ((0, 0), (0, 0), (0, self.hift_frame_capacity - frames))),
            "speech_feat_valid_length": np.array([frames], dtype=np.int32),
            "past_mel": np.pad(state.hift_mel, ((0, 0), (0, 0), (0, self.hift_mel_cache - past_mel))),
            "past_mel_valid_length": np.array([past_mel], dtype=np.int32),
        }
        prepared, f0 = self._run_engine("token2wav_hift_part1", feed, num_outputs=2)
        with self._timed("hift_host"):
            full_source = hift_source(
                torch.from_numpy(f0), self.hift_phase_noise, self.hift_source_noise, *self.hift_source_linear
            )
            if past_source:
                full_source[:, :, :past_source] = torch.from_numpy(state.hift_source)
            source_stft = hift_stft(
                full_source,
                n_fft=self.hift_stft_n_fft,
                hop_length=self.hift_stft_hop_length,
                target_device=torch.device("cpu"),
                target_dtype=torch.float16,
            )
        raw = self._run_engine(
            "token2wav_hift_part2", {"prepared_speech_feat": prepared, "source_stft": source_stft}
        )[0]
        samples = (past_mel + frames) * TOKEN2WAV_HOP_LENGTH
        speech = raw[:, :samples].astype(np.float32)
        source = full_source[:, :, :samples].numpy()

        overlap = self.hift_source_cache
        first_chunk = state.hift_speech.shape[-1] == 0
        if not first_chunk:
            window = np.hamming(2 * overlap).astype(np.float32)
            speech[:, :overlap] = speech[:, :overlap] * window[:overlap] + state.hift_speech * window[overlap:]
        combined = np.concatenate((state.hift_mel, mel.astype(np.float32)), axis=2)
        state.hift_mel = combined[:, :, -self.hift_mel_cache :]
        state.hift_source = source[:, :, -overlap:]
        state.hift_speech = speech[:, -overlap:].copy()
        if last_chunk:
            return speech
        if first_chunk:
            return np.concatenate((np.zeros((1, overlap), dtype=np.float32), speech[:, :-overlap]), axis=1)
        return speech[:, :-overlap]

    def token2wav_stream(self, tokens: Sequence[int], last_chunk: bool) -> np.ndarray:
        if self.lead_base_samples is None:
            # The first chunk of a turn returns its held-back tail as leading zeros
            # unless it is also the last chunk (see ``run_stream_hift``).
            self.lead_base_samples = 0 if last_chunk else self.hift_source_cache
        with self._timed("token2wav_flow", len(tokens)):
            mel = self.run_stream_flow(tokens, last_chunk)
        with self._timed("token2wav_hift", int(mel.shape[2])):
            waveform = self.run_stream_hift(mel, last_chunk)
        if waveform.size:
            # TTFA: the first non-empty Token2Wav waveform, before the lead
            # silence trim (a chunk the trim skips is never run, so not marked).
            self._mark("first_audio")
        return waveform

    def unit_waveform(self, codes: Sequence[int], end_of_turn: bool, force_flush: bool) -> Optional[np.ndarray]:
        """``MiniCPMODuplex._generate_waveform_from_tokens``.

        Codes join the look-ahead buffer. Normally each 25+3 codes run one
        Token2Wav chunk; the first unit of a turn flushes whatever is available
        (at least 3+5 codes) so speech starts at once, and the end of the turn
        flushes the rest. The waveform is returned at the length Token2Wav
        actually produced; no silence samples are padded onto it.

        Deviation: when the first unit of a turn yields too few codes for that
        first chunk (e.g. a one-character unit), the buffer is left-padded with
        silence codes up to the threshold, so the turn's first waveform comes
        out in this unit instead of the next one (keeps TTFA within the unit).
        The padded chunk emits only silence codes (the real codes stay in the
        look-ahead) and is flagged ``silence_only``.
        """
        chunk = TOKEN2WAV_CHUNK_CODES + self.pre_lookahead
        self.token2wav_buffer.extend(codes)
        if self.lead_tts_counting:
            for code in codes:
                if code != STREAM_SILENCE_TOKEN:
                    self.lead_tts_counting = False
                    break
                self.lead_tts_silence_codes += 1
        self._waveform_silence_only = False
        waveforms = []
        emitted: List[int] = []
        first_chunk = self.pre_lookahead + 5
        if force_flush and codes and not end_of_turn and len(self.token2wav_buffer) < first_chunk:
            pad = first_chunk - len(self.token2wav_buffer)
            self.token2wav_buffer = [STREAM_SILENCE_TOKEN] * pad + self.token2wav_buffer
            self.lead_pad_codes += pad
            self.lead_artificial_codes += pad
        force_flush = force_flush or self.t2w.hift_speech.shape[-1] == 0
        if force_flush:
            while len(self.token2wav_buffer) >= first_chunk:
                count = min(chunk, len(self.token2wav_buffer))
                if self._skip_lead_chunk(count - self.pre_lookahead):
                    continue
                self._lead_emit(count - self.pre_lookahead)
                waveforms.append(self.token2wav_stream(self.token2wav_buffer[:count], last_chunk=False))
                emitted.extend(self.token2wav_buffer[: count - self.pre_lookahead])
                self.token2wav_buffer = self.token2wav_buffer[min(TOKEN2WAV_CHUNK_CODES, count - self.pre_lookahead) :]
        else:
            while len(self.token2wav_buffer) >= chunk:
                self._lead_emit(TOKEN2WAV_CHUNK_CODES)
                waveforms.append(self.token2wav_stream(self.token2wav_buffer[:chunk], last_chunk=False))
                emitted.extend(self.token2wav_buffer[:TOKEN2WAV_CHUNK_CODES])
                self.token2wav_buffer = self.token2wav_buffer[TOKEN2WAV_CHUNK_CODES:]
        if end_of_turn and self.token2wav_buffer and not self._skip_lead_chunk(len(self.token2wav_buffer)):
            self._lead_emit(len(self.token2wav_buffer))
            waveforms.append(self.token2wav_stream(self.token2wav_buffer, last_chunk=True))
            emitted.extend(self.token2wav_buffer)
            self.token2wav_buffer = []
        if not waveforms:
            return None
        waveform = np.concatenate([w.reshape(-1) for w in waveforms])
        if self.args.trim_lead_silence:
            waveform = self._trim_lead_silence(waveform)
            if not waveform.size:
                # Only artificial lead silence so far: nothing to play in this unit.
                return None
        if all(code == STREAM_SILENCE_TOKEN for code in emitted):
            self._waveform_silence_only = True
            return waveform
        return waveform

    # ─────────────────────────────────── public ───────────────────────────── #
    def run_unit(
        self,
        audio_waveform: np.ndarray,
        frame_embeds: Optional[torch.Tensor] = None,
        text: Optional[str] = None,
        force_listen: bool = False,
    ) -> DuplexUnitResult:
        """One duplex step: prefill the unit, decode, and synthesize if speaking."""
        unit = self.unit_index
        self.unit_index += 1
        self._stage_times, self._stage_counts, self._unit_marks = {}, {}, {}
        started = time.perf_counter()
        self._unit_started = started

        def finish(is_listen: bool, text_out: str = "", end_of_turn: bool = False, waveform=None,
                   raw: str = "", n_codes: int = 0) -> DuplexUnitResult:
            return DuplexUnitResult(
                unit, is_listen, text_out, end_of_turn, waveform, raw, n_codes,
                dict(self._stage_times), dict(self._stage_counts), time.perf_counter() - started,
                dict(self._unit_marks),
            )

        logits = self.streaming_prefill(audio_waveform, frame_embeds, text)
        if logits is None:
            return finish(True)
        is_listen, end_of_turn, results = self.streaming_generate(logits, force_listen=force_listen)
        raw = self.tokenizer.decode(self.last_unit_tokens)
        if is_listen:
            # Official listen result: no text, end_of_turn reported False.
            return finish(True, raw=raw)
        text_out = self.tokenizer.decode([token for token, _ in results], skip_special_tokens=True)
        if not self.generate_audio:
            return finish(False, text_out, end_of_turn, raw=raw)

        with self._timed("tts"):
            codes, force_flush = self.generate_unit_codes(results, end_of_turn)
        self._stage_counts["tts"] = len(codes)
        waveform = self.unit_waveform(codes, end_of_turn, force_flush)
        if waveform is not None and end_of_turn and self.tts_drained_codes:
            waveform = self._trim_drained_tail(waveform)
        if waveform is not None and end_of_turn and self.tts_drain_capped:
            fade = min(waveform.size, TOKEN2WAV_SAMPLE_RATE * TTS_DRAIN_FADE_MS // 1000)
            waveform = waveform.copy()
            waveform[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        if waveform is not None:
            self._mark("audio_ready")
        if end_of_turn:
            self._reset_token2wav()
        result = finish(False, text_out, end_of_turn, waveform, raw, len(codes))
        result.silence_only = self._waveform_silence_only
        return result

    @staticmethod
    def drop_unspoken_text(result: DuplexUnitResult, reason: str) -> None:
        """Clear the text of the last unit of a reply stopped before ``<|turn_eos|>``.

        The TTS speaks behind the text and Token2Wav keeps look-ahead codes, so
        that unit's words were not spoken; dropping them keeps the text output
        consistent with the audio.
        """
        if result.is_listen or not result.text:
            return
        logger.info(f"  unit {result.unit:3d}: {reason}; dropped its unspoken text {result.text!r}")
        result.text = ""

    def run_segment(
        self, segment: DuplexSegment, max_silence_units: int, max_reply_units: int
    ) -> List[DuplexUnitResult]:
        """Stream one user utterance, then silence until the model's reply ends.

        The utterance is cut into 1 s units; the question text, if any, is fed
        with its last unit (the user asks once the sound has been played).
        Afterwards silence units keep the conversation running (the camera frame
        stays on). The model gets ``max_silence_units`` units to start replying;
        once it speaks, units continue until the turn ends (``<|turn_eos|>``),
        the reply exceeds ``max_reply_units`` (0: no cap) or the LLM context
        cannot hold another unit; a stopped reply drops its last unit's text.
        """
        frame_embeds = None
        if segment.image is not None:
            started = time.perf_counter()
            frame_embeds = self.encode_frame(segment.image)
            self.session_times["visual"] = self.session_times.get("visual", 0.0) + time.perf_counter() - started
        speech_units = math.ceil(len(segment.audio) / UNIT_SAMPLES)
        question_unit = max(speech_units - 1, 0)
        results: List[DuplexUnitResult] = []
        reply_start: Optional[int] = None
        step = 0
        reserve = UNIT_TOKEN_RESERVE + self.args.max_new_speak_tokens_per_chunk
        reserve += 0 if frame_embeds is None else int(frame_embeds.shape[1])
        reserve += len(self.tokenizer.encode(segment.question, add_special_tokens=False)) if segment.question else 0
        while True:
            if self.llm_length + reserve > self.llm_context_length:
                logger.warning(
                    f"segment {segment.name!r}: LLM context {self.llm_context_length} full "
                    f"at {self.llm_length} tokens; stopping"
                )
                if results:
                    self.drop_unspoken_text(results[-1], "LLM context full")
                break
            if step < speech_units:
                chunk = segment.audio[step * UNIT_SAMPLES : (step + 1) * UNIT_SAMPLES]
                chunk = np.pad(chunk, (0, UNIT_SAMPLES - len(chunk))).astype(np.float32)
            else:
                chunk = np.zeros(UNIT_SAMPLES, dtype=np.float32)
            # Transcription/translation must hear the whole utterance: the model
            # would otherwise barge in with a backchannel and close its turn.
            force_listen = self.args.listen_while_user_speaks and step < speech_units - 1
            result = self.run_unit(
                chunk, frame_embeds, segment.question if step == question_unit else None, force_listen
            )
            results.append(result)
            state = "listen..." if result.is_listen else f"speak> {result.text}"
            if result.end_of_turn:
                state += " <turn_eos>"
            logger.info(
                f"  unit {result.unit:3d} [{'user' if step < speech_units else 'wait'}] "
                f"{result.wall:.2f}s | {state}"
            )
            # A backchannel ("嗯，") or an empty turn while the user is still
            # talking is not the answer: the reply starts with the first unit
            # that speaks text at or after the user's last speech unit.
            if reply_start is None and step >= speech_units - 1 and not result.is_listen and result.text.strip():
                reply_start = step
            step += 1
            if step < speech_units:
                continue
            if reply_start is not None:
                if result.end_of_turn or (result.is_listen and self.current_turn_ended):
                    break
                if max_reply_units and step - reply_start >= max_reply_units:
                    logger.warning(
                        f"segment {segment.name!r}: reply reached the --max_reply_units limit "
                        f"({max_reply_units} units) and was truncated; for the complete reply set "
                        f"--max_reply_units 0 (no limit) or a value larger than {max_reply_units}"
                    )
                    self.drop_unspoken_text(result, f"reply exceeded {max_reply_units} units")
                    break
            elif step - speech_units >= max_silence_units:
                logger.warning(f"segment {segment.name!r}: no reply within {max_silence_units} silence units")
                break
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# Outputs
# ═══════════════════════════════════════════════════════════════════════════════
def build_timeline(results: Sequence[DuplexUnitResult], total_units: int) -> np.ndarray:
    """Place actual-length packets on unit arrivals, serializing overlapping audio.

    Short packets leave a genuine gap until the next unit; they are not stretched
    or left-padded. Long end-of-turn packets must finish before the next plays.
    This is the unit-aligned media track, not the compute-latency replay.
    """
    placed = []
    end = 0
    for result in results:
        if result.waveform is None:
            continue
        start = max((result.unit + 1) * TOKEN2WAV_SAMPLE_RATE, end)
        placed.append((start, result.waveform))
        end = start + len(result.waveform)
    track = np.zeros(max(total_units * TOKEN2WAV_SAMPLE_RATE, end), dtype=np.float32)
    for start, waveform in placed:
        track[start : start + len(waveform)] = waveform
    return np.clip(track, -1.0, 1.0)


def collect_turns(results: Sequence[DuplexUnitResult]) -> List[Dict[str, Any]]:
    """Group consecutive speaking units into model turns (closed by ``<|turn_eos|>``)."""
    turns: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for result in results:
        if result.is_listen:
            continue
        if current is None:
            current = {"start_unit": result.unit, "text": "", "waveforms": []}
        current["text"] += result.text
        # Exclude pure silence-code packets from the standalone turn audio.
        if result.waveform is not None and not result.silence_only:
            current["waveforms"].append(result.waveform)
        if result.end_of_turn:
            current["end_unit"] = result.unit
            turns.append(current)
            current = None
    if current is not None:
        current["end_unit"] = None
        turns.append(current)
    # A bare ``<|speak|><|turn_eos|>`` unit opens and closes an empty turn.
    return [turn for turn in turns if turn["text"].strip() or turn["waveforms"]]


# Per-unit stages in report order: (key, label, unit of the processed count).
# llm_prefill excludes nothing; audio_encoder and llm_sampling run inside the
# unit but outside llm_prefill/llm_decode, so the stages add up to the unit wall
# time except for small host glue (embedding lookup, token bookkeeping).
STREAM_STAGES = (
    ("audio_encoder", "Audio encoder", ""),
    ("llm_prefill", "LLM prefill", "tokens"),
    ("llm_decode", "LLM decode", "tokens"),
    ("llm_sampling", "LLM sampling", ""),
    ("tts", "TTS", "codes"),
    ("token2wav_flow", "Token2Wav Flow", "codes"),
    ("token2wav_hift", "Token2Wav HiFT", "frames"),
    ("hift_host", "  (HiFT host)", ""),
)
SESSION_STAGES = (
    ("engine_load", "Engine load"),
    ("voice_prompt", "Voice prompt (Token2Wav)"),
    ("ref_audio_encoder", "Ref audio encoder"),
    ("llm_cache_reset", "LLM cache reset"),
    ("system_prefill", "System prefill"),
    ("visual", "Visual (camera frames)"),
)


def first_audible_offset(waveform: np.ndarray, threshold: float) -> Optional[float]:
    """Seconds into ``waveform`` where its moving RMS first exceeds ``threshold``."""
    window = max(1, TOKEN2WAV_SAMPLE_RATE * AUDIBLE_RMS_WINDOW_MS // 1000)
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if samples.size < window:
        return None
    energy = np.convolve(samples * samples, np.ones(window, dtype=np.float32) / window, mode="valid")
    loud = np.flatnonzero(energy > threshold * threshold)
    return None if not loud.size else float(loud[0]) / TOKEN2WAV_SAMPLE_RATE


def response_latencies(
    results: Sequence[DuplexUnitResult],
    segment_spans: Sequence[Tuple[int, int, int]],
    audible_rms: float = AUDIBLE_RMS_THRESHOLD,
) -> List[Dict[str, Any]]:
    """First text (TTFT), first waveform (TTFA) and first audible latency per user segment.

    Units run back to back here, so their measured walls are replayed on a real
    time line: unit ``i`` arrives at ``(i + 1)`` s and starts at
    ``max(arrival, previous unit end)``. The user finishes speaking when the
    segment's last input unit arrives. Each latency is

        (speech end -> that unit's audio encoded)   # queueing + audio encoder
      + (audio encoded -> first spoken text token / first Token2Wav waveform)

    so a session that keeps up with real time reports only the last chunk's
    encoding as the first term, and a lagging one also its audio backlog.

    The First Audible Latency is when the listener hears the reply: a player
    starts each unit's waveform once it is ready (``audio_ready``) and the
    previous one has finished, and the latency ends at the first sample whose
    10 ms RMS exceeds ``audible_rms``. It includes the silence the waveform
    starts with (model-generated silence, HiFT lead-in and TTS onset).
    ``segment_spans`` holds ``(first result index, result count, speech units)``.
    """
    starts, previous_end = [], 0.0
    for index, result in enumerate(results):
        start = max((index + 1) * AUDIO_CHUNK_MS / 1000, previous_end)
        starts.append(start)
        previous_end = start + result.wall
    latencies = []
    for begin, count, speech_units in segment_spans:
        if count <= 0:
            continue
        # A segment stopped early (LLM context full) has fewer units than its audio.
        last_input = begin + min(max(speech_units - 1, 0), count - 1)
        speech_end = (last_input + 1) * AUDIO_CHUNK_MS / 1000
        entry: Dict[str, Any] = {
            "segment": len(latencies),
            "last_input_unit": results[last_input].unit,
            "backlog_s": round(max(starts[last_input] - speech_end, 0.0), 6),
        }
        audio_done = starts[last_input] + results[last_input].marks.get("audio_done", results[last_input].wall)
        entry["speech_end_to_audio_done_s"] = round(audio_done - speech_end, 6)
        for event in ("first_text", "first_audio"):
            hit = next((i for i in range(last_input, begin + count) if event in results[i].marks), None)
            if hit is None:
                continue
            at = starts[hit] + results[hit].marks[event]
            entry[f"{event}_unit"] = results[hit].unit
            entry[f"audio_done_to_{event}_s"] = round(at - audio_done, 6)
            entry[f"{event}_latency_s"] = round(at - speech_end, 6)
        play_end = 0.0
        for index in range(last_input, begin + count):
            result = results[index]
            if result.waveform is None or "audio_ready" not in result.marks:
                continue
            play_start = max(starts[index] + result.marks["audio_ready"], play_end)
            play_end = play_start + result.waveform.size / TOKEN2WAV_SAMPLE_RATE
            offset = first_audible_offset(result.waveform, audible_rms)
            if offset is None:
                continue
            at = play_start + offset
            entry["first_audible_unit"] = result.unit
            entry["first_audible_offset_s"] = round(offset, 6)
            entry["audio_done_to_first_audible_s"] = round(at - audio_done, 6)
            entry["first_audible_latency_s"] = round(at - speech_end, 6)
            break
        latencies.append(entry)
    return latencies


def format_stream_report(
    pipeline: "MiniCPMO45HmmDuplexPipeline",
    results: Sequence[DuplexUnitResult],
    elapsed: float,
    segment_spans: Sequence[Tuple[int, int, int]] = (),
) -> Tuple[str, Dict[str, Any]]:
    """Format the session and per-unit timings; returns the text and its JSON form.

    A full-duplex session is real time when every 1 s unit finishes within 1 s,
    so the per-unit wall time (mean / p90 / max over speaking units) is the
    figure to compare against 1 s, alongside the overall RTF.
    """
    units = len(results)
    speaking = [r for r in results if not r.is_listen]
    walls = np.array([r.wall for r in results]) if results else np.zeros(1)
    speak_walls = np.array([r.wall for r in speaking]) if speaking else np.zeros(1)
    first_audio = next((r for r in results if r.waveform is not None), None)

    lines = ["=" * 72, "          MiniCPM-o-4.5 Full-Duplex HMM Performance", "=" * 72]
    lines.append("Session setup (once):")
    session = {}
    for key, label in SESSION_STAGES:
        if key not in pipeline.session_times:
            continue
        value = pipeline.session_times[key]
        session[key] = round(value, 6)
        extra = ""
        if key == "voice_prompt":
            extra = f" | {pipeline.voice_prompt_source}"
        elif key == "system_prefill":
            tokens = pipeline.session_counts.get("system_prefill", 0)
            extra = f" | {tokens} tokens | {fmt_tokens_per_s(tokens, value)}"
        elif key == "ref_audio_encoder":
            extra = f" | {pipeline.session_counts.get('ref_audio_tokens', 0)} tokens | {pipeline.ref_embeds_source}"
        lines.append(f"  {label:26s}{fmt_ms(value):>14s}{extra}")

    lines.append("-" * 72)
    lines.append(f"Units: {units} ({len(speaking)} speaking, {units - len(speaking)} listening)")
    lines.append(f"  {'Stage':22s}{'total':>12s}{'per unit':>12s}{'per spk unit':>14s}   throughput")
    stages = {}
    for key, label, unit in STREAM_STAGES:
        total = sum(r.stage_times.get(key, 0.0) for r in results)
        if total <= 0:
            continue
        count = sum(r.stage_counts.get(key, 0) for r in results)
        speak_total = sum(r.stage_times.get(key, 0.0) for r in speaking)
        throughput = fmt_tokens_per_s(count, total).replace("tokens", unit) if unit and count else ""
        stages[key] = {"total_s": round(total, 6), "count": count}
        lines.append(
            f"  {label:22s}{fmt_ms(total):>12s}{fmt_ms(total / max(units, 1)):>12s}"
            f"{fmt_ms(speak_total / max(len(speaking), 1)):>14s}   {throughput}"
        )
    lines.append("-" * 72)
    lines.append(
        f"Unit wall:    mean {fmt_ms(float(walls.mean()))} | speaking mean {fmt_ms(float(speak_walls.mean()))} "
        f"p90 {fmt_ms(float(np.percentile(speak_walls, 90)))} max {fmt_ms(float(speak_walls.max()))}"
    )
    over = int((walls > 1.0).sum())
    lines.append(f"Real time:    {over}/{units} units exceed their 1 s budget | RTF {elapsed / max(units, 1):.3f}")
    if first_audio is not None:
        lines.append(f"First audio:  unit {first_audio.unit}, ready {fmt_ms(first_audio.wall)} after its input")
    audible_rms = getattr(pipeline.args, "audible_rms", AUDIBLE_RMS_THRESHOLD)
    latencies = response_latencies(results, segment_spans, audible_rms)
    if latencies:
        lines.append("-" * 72)
        lines.append("Response latency after the user stops speaking (1 s real-time unit replay):")
    for entry in latencies:
        lines.append(
            f"  segment {entry['segment']}: speech end at unit {entry['last_input_unit']} | "
            f"backlog {fmt_ms(entry['backlog_s'])} | audio done +{fmt_ms(entry['speech_end_to_audio_done_s'])}"
        )
        latency_stage_labels = {"first_text": "LLM", "first_audio": "LLM/TTS", "first_audible": "LLM/TTS/play"}
        for event, label in (
            ("first_text", "TTFT (text)"),
            ("first_audio", "TTFA (wave)"),
            ("first_audible", "First audible"),
        ):
            if f"{event}_latency_s" not in entry:
                lines.append(f"    {label:16s} -")
                continue
            extra = ""
            if event == "first_audible":
                extra = f" (+{fmt_ms(entry['first_audible_offset_s'])} into its wave, RMS > {audible_rms:g})"
            lines.append(
                f"    {label:16s}{fmt_ms(entry[f'{event}_latency_s']):>12s}"
                f" = audio {fmt_ms(entry['speech_end_to_audio_done_s'])}"
                f" + {latency_stage_labels[event]} {fmt_ms(entry[f'audio_done_to_{event}_s'])}"
                f" | unit {entry[f'{event}_unit']}{extra}"
            )
    lines.append(f"E2E:          {fmt_ms(elapsed)} for {units} s of session (excludes session setup)")
    lines.append("=" * 72)
    report = {
        "session": session,
        "stages": stages,
        "units": units,
        "speaking_units": len(speaking),
        "unit_wall_mean_s": round(float(walls.mean()), 6),
        "speak_unit_wall_mean_s": round(float(speak_walls.mean()), 6),
        "speak_unit_wall_p90_s": round(float(np.percentile(speak_walls, 90)), 6),
        "speak_unit_wall_max_s": round(float(speak_walls.max()), 6),
        "units_over_budget": over,
        "processing_s": round(elapsed, 6),
        "rtf": round(elapsed / max(units, 1), 6),
        "response_latency": latencies,
    }
    return "\n".join(lines), report


def load_wav(path: Path) -> np.ndarray:
    return load_audio(str(path), SPEECH_TOKENIZER_SAMPLE_RATE).numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    args = get_args()
    logger.info(f"args: {args}")
    torch.manual_seed(int(args.seed))
    torch.set_num_threads(args.threads)
    from PIL import Image

    mode = EXAMPLES_MODE[args.example_idx]
    data_dir = Path(args.data_dir)
    task_prompt = None
    # Each segment is one user utterance; the media and questions match demo.py.
    # Conversational examples put the reference voice in the system prompt, as
    # the official duplex ``prepare`` does. asr/translate reproduce the user
    # audio, so the reference speech would compete with it there; they keep it
    # for Token2Wav only and listen until the user has finished speaking.
    if mode == "omni":
        image_path = Path(args.image) if args.image else data_dir / "cars.jpg"
        audio_path = Path(args.audio) if args.audio else data_dir / "cough.wav"
        question = first_not_none(args.question, "结合图像和音频内容，用一句话简述你看到了什么又听到了什么？")
        segments = [DuplexSegment(load_wav(audio_path), Image.open(image_path).convert("RGB"), question, mode)]
        args.ref_audio_in_prompt = True
    elif mode == "conv":
        audio_path = data_dir / "comment0.wav"
        question = "comment0.wav -> comment1.wav"
        segments = [DuplexSegment(load_wav(data_dir / name), name=name) for name in ("comment0.wav", "comment1.wav")]
        args.ref_audio_in_prompt = True
    elif mode == "vlm":
        image_path = Path(args.image) if args.image else data_dir / "2233.jpg"
        audio_path = None
        question = first_not_none(args.question, "请描述一下这张图片的内容。")
        segments = [DuplexSegment(np.zeros(0, dtype=np.float32), Image.open(image_path).convert("RGB"), question, mode)]
        args.ref_audio_in_prompt = True
    elif mode == "music":
        audio_path = Path(args.audio) if args.audio else data_dir / "music.mp3"
        question = first_not_none(args.question, "描述这首乐曲的风格、节奏、力度和情感表达，并指出使用的乐器。用尽量长和详细的语言描述。")
        segments = [DuplexSegment(load_wav(audio_path), question=question, name=mode)]
        args.ref_audio_in_prompt = True
    elif mode == "asr":
        audio_path = data_dir / "asr_zh.wav"
        question = first_not_none(args.question, "请将这段中文语音转换为纯文本。")
        segments = [DuplexSegment(load_wav(audio_path), question=question, name=mode)]
        task_prompt = ASR_TASK_PROMPT
        args.listen_while_user_speaks = True
    elif mode == "translate":
        audio_path = data_dir / "asr_en.wav"
        question = first_not_none(args.question, "请听这段英文语音，并将其内容翻译成中文。")
        segments = [DuplexSegment(load_wav(audio_path), question=question, name=mode)]
        task_prompt = TRANSLATE_TASK_PROMPT
        args.listen_while_user_speaks = True
    elif mode == "llm":
        # Text only: the question is fed with the first (silent) unit. With no
        # user audio the model would answer the reference speech in the prompt,
        # so the voice is kept for Token2Wav only, as in asr/translate.
        audio_path = None
        question = first_not_none(args.question, "请介绍一下存算一体技术。")
        segments = [DuplexSegment(np.zeros(0, dtype=np.float32), question=question, name=mode)]
    else:
        raise ValueError(f"Unsupported example mode: {mode}")

    if args.system_prompt is None:
        args.system_prompt = f"{DEFAULT_SYSTEM_PROMPT} {task_prompt}" if task_prompt else DEFAULT_SYSTEM_PROMPT
    # The reference voice only enters the prompt for speech output.
    args.ref_audio_in_prompt = args.ref_audio_in_prompt and args.generate_audio and bool(args.ref_audio)
    # Token2Wav clones --ref_audio, else the input audio (``MiniCPMO.chat`` uses
    # the first audio of the messages).
    voice_audio = args.ref_audio or (str(audio_path) if audio_path else None)
    if args.generate_audio and voice_audio is None:
        raise ValueError(f"{mode} has no input audio; speech output needs --ref_audio")

    # The voice cache holds what the ref audio pipeline computes from the voice
    # audio: the LLM audio embeddings (offline encoder) and the Token2Wav prompt
    # cache (speaker / speech tokenizer / Flow prompt graphs). Both only depend
    # on the wav, --seed and those engines, which the cache key records.
    voice_key = voice_cache_key(args, voice_audio) if voice_audio else None
    voice_cache = None
    if args.ref_audio_cache and args.generate_audio and voice_audio:
        voice_cache = load_voice_cache(args.ref_audio_cache, voice_key)
    pipeline = MiniCPMO45HmmDuplexPipeline(args, voice_audio, voice_cache)
    os.makedirs(args.output_dir, exist_ok=True)

    ref_embeds = None
    pipeline.ref_embeds_source = "-"
    need_embeds = args.ref_audio_in_prompt or (args.save_ref_audio_cache and args.generate_audio and voice_audio)
    if need_embeds:
        started = time.perf_counter()
        if voice_cache is not None and args.ref_audio_in_prompt:
            ref_embeds = voice_cache["audio_embeds"].clone()
            pipeline.ref_embeds_source = "cache"
        else:
            # The prompt holds --ref_audio; a cache saved without it embeds the voice audio.
            ref_embeds = pipeline.encode_audio_offline(load_wav(Path(args.ref_audio or voice_audio)))
            pipeline.ref_embeds_source = "computed"
        pipeline.session_times["ref_audio_encoder"] = time.perf_counter() - started
        pipeline.session_counts["ref_audio_tokens"] = int(ref_embeds.shape[0])
    if args.save_ref_audio_cache:
        if not (args.generate_audio and voice_audio):
            raise ValueError("--save_ref_audio_cache needs speech output and a voice audio")
        if voice_cache is not None:
            raise ValueError("--save_ref_audio_cache recomputes the voice; do not combine it with a valid --ref_audio_cache")
        os.makedirs(os.path.dirname(os.path.abspath(args.save_ref_audio_cache)), exist_ok=True)
        torch.save(pipeline.export_voice_cache(voice_key, voice_audio, ref_embeds), args.save_ref_audio_cache)
        logger.info(f"Voice cache saved: {args.save_ref_audio_cache}")
    pipeline.prepare(args.system_prompt, ref_embeds if args.ref_audio_in_prompt else None)

    started = time.time()
    results: List[DuplexUnitResult] = []
    user_track: List[np.ndarray] = []
    segment_spans: List[Tuple[int, int, int]] = []
    for segment in segments:
        logger.info(f"=== User segment {segment.name!r}: {len(segment.audio) / UNIT_SAMPLES:.2f}s ===")
        segment_results = pipeline.run_segment(segment, args.max_silence_units, args.max_reply_units)
        segment_spans.append((len(results), len(segment_results), math.ceil(len(segment.audio) / UNIT_SAMPLES)))
        results.extend(segment_results)
        # A segment stopped early (LLM context full) ran fewer units than its audio.
        samples = len(segment_results) * UNIT_SAMPLES
        audio = np.pad(segment.audio, (0, max(samples - len(segment.audio), 0)))
        user_track.append(audio[:samples])
    elapsed = time.time() - started
    total_units = len(results)

    turns = collect_turns(results)
    turn_meta = []
    for index, turn in enumerate(turns):
        entry = {key: turn[key] for key in ("start_unit", "end_unit", "text")}
        with open(os.path.join(args.output_dir, f"{mode}_turn{index}.txt"), "w", encoding="utf-8") as handle:
            handle.write(turn["text"] + "\n")
        if turn["waveforms"]:
            path = os.path.join(args.output_dir, f"{mode}_turn{index}.wav")
            duration, rms = write_wav(path, torch.from_numpy(np.concatenate(turn["waveforms"])), TOKEN2WAV_SAMPLE_RATE)
            entry.update(audio_path=path, duration_s=round(duration, 3), rms=round(rms, 6))
        turn_meta.append(entry)
        print(f"[Turn {index}] units {turn['start_unit']}-{turn['end_unit']}: {turn['text']}")

    if args.generate_audio:
        import torchaudio

        ai_track = build_timeline(results, total_units)
        ai_path = os.path.join(args.output_dir, f"{mode}_duplex_ai.wav")
        write_wav(ai_path, torch.from_numpy(ai_track), TOKEN2WAV_SAMPLE_RATE)
        user = torch.from_numpy(np.concatenate(user_track)).float().unsqueeze(0)
        user = torchaudio.functional.resample(user, SPEECH_TOKENIZER_SAMPLE_RATE, TOKEN2WAV_SAMPLE_RATE)[0].numpy()
        mix = np.zeros(max(len(user), len(ai_track)), dtype=np.float32)
        mix[: len(user)] += user
        mix[: len(ai_track)] += ai_track
        mix_path = os.path.join(args.output_dir, f"{mode}_duplex_mix.wav")
        write_wav(mix_path, torch.from_numpy(np.clip(mix, -1.0, 1.0)), TOKEN2WAV_SAMPLE_RATE)
        print(f"[Result] AI track: {ai_path}\n[Result] user + AI mix: {mix_path}")

    report_text, perf = format_stream_report(pipeline, results, elapsed, segment_spans)
    units_log = [
        {
            "unit": r.unit,
            "is_listen": r.is_listen,
            "text": r.text,
            "end_of_turn": r.end_of_turn,
            "raw": r.raw,
            "n_codes": r.n_codes,
            "audio_samples": 0 if r.waveform is None else int(len(r.waveform)),
            "wall_s": round(r.wall, 6),
            "stages_s": {key: round(value, 6) for key, value in r.stage_times.items()},
            "marks_s": {key: round(value, 6) for key, value in r.marks.items()},
        }
        for r in results
    ]
    metadata = {
        "example_idx": args.example_idx,
        "mode": mode,
        "question": question,
        "voice_audio": voice_audio if args.generate_audio else None,
        "ref_audio_in_prompt": args.ref_audio_in_prompt,
        "duplex": True,
        "tts_requested": bool(args.generate_audio),
        "voice_prompt_source": getattr(pipeline, "voice_prompt_source", None),
        "units": total_units,
        "llm_session_length": pipeline.llm_length,
        "performance": perf,
        "turns": turn_meta,
        "unit_log": units_log,
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_dir, "output.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(turn["text"] for turn in turns) + "\n")
    print(report_text)
    print(f"[Result] saved to {args.output_dir}")

if __name__ == "__main__":
    main()
