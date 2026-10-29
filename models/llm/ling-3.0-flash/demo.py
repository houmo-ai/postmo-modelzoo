#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

"""Run Ling 3.0 Flash HMM/HMMS artifacts on XH2."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

MODEL_ROOT = Path(__file__).resolve().parent
IMODELZOO_ROOT = MODEL_ROOT.parents[2]
sys.path.insert(0, str(IMODELZOO_ROOT / "utils" / "python"))

from houmo_engine.perf import PerfTracker

DEFAULT_CONFIG_PATH = MODEL_ROOT / "configs" / "ling-3.0-flash.yml"
E2E_STAGE = "llm.e2e"
TTFT_STAGE = "llm.ttft"


def _resolve_model_root(model, config):
    if model:
        return Path(model).expanduser().resolve()
    config_path = Path(config or DEFAULT_CONFIG_PATH).expanduser()
    with config_path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    save_dir = os.getenv("HMATC_SAVE_DIR") or data.get("save_dir") or "./output"
    target = data.get("target") or os.getenv("HOUMO_TARGET") or "xh2"
    if not isinstance(save_dir, str) or not save_dir.strip():
        raise ValueError("save_dir must be a non-empty string")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty string")
    if target != "xh2":
        raise ValueError(f"Unsupported target: {target}; only xh2 is supported")
    return (Path(save_dir).expanduser() / target).resolve()


def _parse_devices(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise argparse.ArgumentTypeError("device must look like 0 or 0,1")
    try:
        devices = [int(part) for part in parts]
    except ValueError as error:
        raise argparse.ArgumentTypeError("device IDs must be integers") from error
    if any(device < 0 for device in devices):
        raise argparse.ArgumentTypeError("device IDs must be non-negative")
    if len(devices) != len(set(devices)):
        raise argparse.ArgumentTypeError("device IDs must not repeat")
    if len(devices) > 4:
        raise argparse.ArgumentTypeError("at most four devices are supported")
    return devices


def _find_unique(root: Path, pattern: str, role: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {role} artifact matching {pattern!r} under {root}; "
            f"found {[path.name for path in matches]}"
        )
    return matches[0]


def _names(runtime, outputs=False) -> set[str]:
    kind = "output" if outputs else "input"
    count = getattr(runtime, f"get_num_{kind}s")()
    getter = getattr(runtime, f"get_{kind}_name")
    return {getter(index) for index in range(count)}


def _resolve_name(runtime, name: str, *, outputs: bool = False) -> str:
    logical_name = name.removesuffix(".hmcc.format")
    matches = [
        item
        for item in _names(runtime, outputs)
        if item.removesuffix(".hmcc.format") == logical_name
    ]
    if len(matches) != 1:
        kind = "output" if outputs else "input"
        raise RuntimeError(f"expected one {kind} {name!r}, found {matches}")
    return matches[0]


def _cache_groups(names):
    names = tuple(names)
    attention = sorted(
        name
        for name in names
        if name.removesuffix(".hmcc.format").endswith(
            ("_self_attn_kcache_input", "_self_attn_vcache_input")
        )
    )
    conv = sorted(name for name in names if name.startswith("past_conv_cache_"))
    recurrent = sorted(
        name for name in names if name.startswith("past_recurrent_state_")
    )
    return attention, conv, recurrent


def _cache_contract(runtime, *, require_outputs: bool):
    inputs = _names(runtime)
    outputs = _names(runtime, outputs=True)
    attention, conv, recurrent = _cache_groups(inputs)
    if not attention or not recurrent:
        raise RuntimeError("Ling runtime is missing attention or recurrent caches")

    # Conv cache must be updated by both graphs. Prefill does not export
    # recurrent state, whereas decode does.
    for name in conv:
        output = name.replace("past_conv_cache_", "conv_cache_out_")
        if output not in outputs:
            raise RuntimeError(f"runtime is missing cache output {output!r}")
    if require_outputs:
        for name in recurrent:
            output = name.replace("past_recurrent_state_", "recurrent_state_out_")
            if output not in outputs:
                raise RuntimeError(f"runtime is missing cache output {output!r}")
    state_outputs = []
    for name in conv + recurrent:
        if name in conv:
            output = name.replace("past_conv_cache_", "conv_cache_out_")
        else:
            output = name.replace("past_recurrent_state_", "recurrent_state_out_")
        if output in outputs:
            state_outputs.append((name, output))
    return attention + conv + recurrent, state_outputs


def _bind_caches(prefill, decode, *, alias_state: bool):
    prefill_names, prefill_state_outputs = _cache_contract(
        prefill,
        require_outputs=False,
    )
    decode_names, decode_state_outputs = _cache_contract(
        decode,
        require_outputs=True,
    )
    if decode_names != prefill_names:
        raise RuntimeError("prefill/decode cache inputs are inconsistent")

    attention, conv, recurrent = _cache_groups(prefill_names)
    bind_names = attention + conv + recurrent if alias_state else attention
    for name in bind_names:
        cache = prefill.get_dev_input(name)
        try:
            if alias_state:
                decode.set_dev_input(name, cache)
            else:
                decode.set_input(name, cache)
        except Exception as error:
            raise RuntimeError(f"failed to bind cache input {name!r}") from error
        if not alias_state or name in attention:
            continue
        if name in conv:
            output = name.replace("past_conv_cache_", "conv_cache_out_")
        else:
            output = name.replace("past_recurrent_state_", "recurrent_state_out_")
        if (name, output) in prefill_state_outputs:
            prefill.set_dev_output(output, cache)
        decode.set_dev_output(output, cache)
    return attention, conv + recurrent, prefill_state_outputs, decode_state_outputs


def _set(runtime, name: str, value) -> None:
    name = _resolve_name(runtime, name)
    info = runtime.get_input_info(name)
    expected = tuple(int(dim) for dim in info.shape)
    array = np.asarray(value)
    if array.shape != expected:
        if array.size != math.prod(expected):
            raise RuntimeError(f"Input {name!r} expects {expected}, got {array.shape}")
        array = array.reshape(expected)
    runtime.set_input(name, array.astype(np.dtype(info.dtype), copy=False))


def _update_state_caches(backend_runtime, runtime, state_outputs) -> None:
    for input_name, output_name in state_outputs:
        runtime.get_dev_output(output_name).copy_to(runtime.get_dev_input(input_name))


class LingRuntime:
    """Ling HMM prefill/decode runtime."""

    def __init__(self, args, perf):
        import tcim_lite

        backend_runtime = tcim_lite.runtime
        manager = backend_runtime.WeightManager(
            backend_runtime.DevManager(args.devices, "Xh2HalBackend")
        )
        prefill = backend_runtime.load(
            args.prefill_path,
            option=backend_runtime.Option(manager),
        )
        prefill_cache_names, _ = _cache_contract(
            prefill,
            require_outputs=False,
        )
        attention_names, _, _ = _cache_groups(prefill_cache_names)
        decode_option = backend_runtime.Option(manager)
        decode_option.set_dummy_tensors(attention_names)
        decode = backend_runtime.load(
            args.decode_path,
            option=decode_option,
        )
        self._initialize_runtime(
            args,
            perf,
            backend_runtime,
            prefill,
            decode,
            state_caches_aliased=False,
        )

    def _initialize_runtime(
        self,
        args,
        perf,
        backend_runtime,
        prefill,
        decode,
        *,
        state_caches_aliased: bool,
    ) -> None:
        import torch
        from transformers import TokenizersBackend

        self.args = args
        self.perf = perf
        self.rng = np.random.default_rng(args.seed)
        self.backend_runtime = backend_runtime
        self.prefill = prefill
        self.decode = decode
        self.state_caches_aliased = state_caches_aliased
        (
            self.attention_cache_names,
            self.state_cache_names,
            self.prefill_state_outputs,
            self.decode_state_outputs,
        ) = _bind_caches(
            self.prefill,
            self.decode,
            alias_state=state_caches_aliased,
        )

        shape = self.prefill.get_input_info(
            _resolve_name(self.prefill, "input_1")
        ).shape
        self.prefill_length = int(shape[1])
        self.hidden_size = int(shape[2])
        cache_lengths = [
            int(self.decode.get_input_info(name).shape[2])
            for name in _names(self.decode)
            if "kcache" in name
        ]
        if not cache_lengths:
            raise RuntimeError("Ling decode has no attention cache inputs")
        self.context_length = max(cache_lengths)

        saved = torch.load(
            args.embedding_path,
            map_location="cpu",
            weights_only=False,
        )
        weight = saved["weight"] if isinstance(saved, dict) else saved.weight
        self.embedding = weight.reshape(-1, self.hidden_size).float()
        self.tokenizer = TokenizersBackend.from_pretrained(
            args.tokenizer_dir,
            trust_remote_code=True,
        )
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")
        self.pad_embedding = self.embedding[int(pad_token_id)].numpy()

    def _clear_state(self) -> None:
        for runtime in (self.prefill, self.decode):
            for name in _names(runtime):
                runtime.get_dev_input(name).set_zero()
            for name in _names(runtime, outputs=True):
                runtime.get_dev_output(name).set_zero()

    def _copy_prefill_states_to_decode(self) -> None:
        if self.state_caches_aliased:
            if self.args.debug:
                print(
                    "[debug] prefill recurrent state: shared device buffers",
                    file=sys.stderr,
                    flush=True,
                )
            return
        for input_name in self.state_cache_names:
            self.prefill.get_dev_input(input_name).copy_to(
                self.decode.get_dev_input(input_name)
            )
        if self.args.debug:
            print(
                "[debug] copied prefill conv/recurrent state to decode",
                file=sys.stderr,
                flush=True,
            )

    def _prompt_ids(self, question: str, system_prompt: str | None):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.args.enable_thinking,
        )
        return self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]

    def _sample(self, logits, history: list[int]) -> int:
        values = np.asarray(logits, dtype=np.float64).reshape(-1).copy()
        if self.args.repetition_penalty != 1.0:
            for token in set(history):
                values[token] = (
                    values[token] / self.args.repetition_penalty
                    if values[token] >= 0
                    else values[token] * self.args.repetition_penalty
                )
        if not self.args.do_sample or self.args.temperature <= 0:
            return int(np.argmax(values))
        values /= self.args.temperature
        if self.args.top_k and self.args.top_k < values.size:
            keep = np.argpartition(values, -self.args.top_k)[-self.args.top_k :]
            mask = np.ones(values.size, dtype=bool)
            mask[keep] = False
            values[mask] = -np.inf

        probabilities = np.exp(values - np.max(values))
        probabilities /= probabilities.sum()
        if self.args.top_p < 1.0:
            order = np.argsort(probabilities)[::-1]
            cumulative = np.cumsum(probabilities[order])
            remove = cumulative > self.args.top_p
            remove[1:] = remove[:-1].copy()
            remove[0] = False
            probabilities[order[remove]] = 0.0
            probabilities /= probabilities.sum()
        return int(self.rng.choice(values.size, p=probabilities))

    def _debug_token(self, stage: str, logits, token: int) -> None:
        if not self.args.debug:
            return
        values = np.asarray(logits, dtype=np.float32).reshape(-1)
        count = min(5, values.size)
        indices = np.argpartition(values, -count)[-count:]
        indices = indices[np.argsort(values[indices])[::-1]]
        candidates = [
            (int(index), self.tokenizer.decode([int(index)]), float(values[index]))
            for index in indices
        ]
        print(
            f"[debug] {stage}: selected=({token}, "
            f"{self.tokenizer.decode([token])!r}), top={candidates}",
            file=sys.stderr,
            flush=True,
        )

    def _set_prefill_inputs(self, embeds, start: int, valid: int) -> int:
        chunk = embeds[:, start : start + self.prefill_length]
        length = int(chunk.shape[1])
        padded = np.empty(
            (1, self.prefill_length, self.hidden_size),
            dtype=np.float16,
        )
        padded[...] = self.pad_embedding
        padded[:, :length] = chunk.numpy()
        _set(self.prefill, "input_1", padded)
        _set(self.prefill, "valid_length", [valid])
        _set(self.prefill, "current_length", [length])
        _set(
            self.prefill,
            "linear_attn_mask",
            [[1.0] * length + [0.0] * (self.prefill_length - length)],
        )
        return length

    def generate(
        self, question: str, system_prompt: str | None = None, *, streamer=None
    ):
        import torch
        import torch.nn.functional as functional

        self.perf.reset(preserve_prefixes=("llm.init",))
        self.perf.start(E2E_STAGE)
        e2e_active = True
        ttft_active = self.args.max_new_tokens > 0
        if ttft_active:
            self.perf.start(TTFT_STAGE)
        try:
            valid = 0
            logits = None
            with self.perf.scope("llm.prefill"):
                with self.perf.scope("llm.prefill.preprocess"):
                    self._clear_state()
                    input_ids = self._prompt_ids(question, system_prompt)
                    history = input_ids.reshape(-1).tolist()
                    if len(history) >= self.context_length:
                        raise ValueError(
                            f"Prompt has {len(history)} tokens, but context capacity is "
                            f"{self.context_length}"
                        )
                    embeds = functional.embedding(input_ids, self.embedding)
                for start in range(0, embeds.shape[1], self.prefill_length):
                    with self.perf.scope("llm.prefill.set_input"):
                        length = self._set_prefill_inputs(embeds, start, valid)
                    with self.perf.scope("llm.prefill.infer"):
                        self.prefill.run()
                        self.prefill.sync()
                    with self.perf.scope("llm.prefill.get_output"):
                        logits = self.prefill.get_output(
                            _resolve_name(self.prefill, "logits", outputs=True)
                        ).numpy()
                    with self.perf.scope("llm.prefill.postprocess"):
                        if not self.state_caches_aliased:
                            _update_state_caches(
                                self.backend_runtime,
                                self.prefill,
                                self.prefill_state_outputs,
                            )
                        valid += length
                with self.perf.scope("llm.prefill.postprocess"):
                    self._copy_prefill_states_to_decode()
                    token = (
                        self._sample(logits, history)
                        if self.args.max_new_tokens > 0
                        else self.tokenizer.eos_token_id
                    )
                    self._debug_token("prefill", logits, token)

            if ttft_active:
                self.perf.end(TTFT_STAGE)
                ttft_active = False

            generated = []
            decode_tokens = 0
            eos = self.tokenizer.eos_token_id
            if self.args.max_new_tokens > 0 and token != eos:
                generated.append(token)
                history.append(token)
                if streamer is not None:
                    streamer.put(torch.tensor([token]))
            with self.perf.scope("llm.decode"):
                while (
                    token != eos
                    and len(generated) < self.args.max_new_tokens
                    and valid < self.context_length
                ):
                    with self.perf.scope("llm.decode.preprocess"):
                        embedding = self.embedding[token].numpy().reshape(1, 1, -1)
                    with self.perf.scope("llm.decode.set_input"):
                        _set(self.decode, "input_1", embedding)
                        _set(self.decode, "valid_length", [valid])
                        _set(self.decode, "current_length", [1])
                        _set(self.decode, "linear_attn_mask", [[1.0]])
                    with self.perf.scope("llm.decode.infer"):
                        self.decode.run()
                        self.decode.sync()
                    decode_tokens += 1
                    with self.perf.scope("llm.decode.get_output"):
                        logits = self.decode.get_output(
                            _resolve_name(self.decode, "logits", outputs=True)
                        ).numpy()
                    with self.perf.scope("llm.decode.postprocess"):
                        if not self.state_caches_aliased:
                            _update_state_caches(
                                self.backend_runtime,
                                self.decode,
                                self.decode_state_outputs,
                            )
                        valid += 1
                        token = self._sample(logits, history)
                        self._debug_token(f"decode[{decode_tokens}]", logits, token)
                        if token != eos:
                            generated.append(token)
                            history.append(token)
                            if streamer is not None:
                                streamer.put(torch.tensor([token]))

            if streamer is not None:
                streamer.end()
            self.perf.set_metrics(
                "llm",
                input_tokens=int(input_ids.numel()),
                output_tokens=len(generated),
                decode_tokens=decode_tokens,
            )
            self.perf.end(E2E_STAGE)
            e2e_active = False
            return self.tokenizer.decode(generated, skip_special_tokens=True)
        finally:
            if ttft_active:
                self.perf.end(TTFT_STAGE)
            if e2e_active:
                self.perf.end(E2E_STAGE)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--model",
        help="compiled target root; mutually exclusive with --config",
    )
    model_source.add_argument(
        "-c", "--config", help="HMATC configuration used to locate compiled artifacts"
    )
    parser.add_argument("--question", default="你好，请介绍下存算一体的技术优势。")
    parser.add_argument("--system_prompt", default=None)
    parser.add_argument("--max_new_tokens", "--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="sample tokens instead of using deterministic greedy decoding",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_k", "--top-k", type=int, default=20)
    parser.add_argument("--top_p", "--top-p", type=float, default=0.95)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "-d",
        "--device",
        dest="devices",
        type=_parse_devices,
        default=[0, 1, 2, 3],
        metavar="IDS",
        help="comma-separated runtime device IDs (default: 0,1,2,3)",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0:
        parser.error("max_new_tokens must be non-negative")
    if args.temperature < 0:
        parser.error("temperature must be non-negative")
    if args.top_k is not None and args.top_k <= 0:
        parser.error("top_k must be positive")
    if not 0 < args.top_p <= 1:
        parser.error("top_p must be in (0, 1]")
    if args.repetition_penalty <= 0:
        parser.error("repetition_penalty must be positive")

    root = _resolve_model_root(args.model, args.config)
    if not root.is_dir():
        raise NotADirectoryError(f"Model artifact directory does not exist: {root}")
    extension = ".hmms" if len(args.devices) > 1 else ".hmm"
    args.prefill_path = str(_find_unique(root, f"*_prefill{extension}", "prefill"))
    args.decode_path = str(_find_unique(root, f"*_decode{extension}", "decode"))
    args.embedding_path = str(root / "hmquant" / "quant_embedding.pt")
    args.tokenizer_dir = str(root / "hmquant" / "hf_config")
    for path in (args.embedding_path, args.tokenizer_dir):
        if not Path(path).exists():
            raise FileNotFoundError(f"Required runtime asset does not exist: {path}")
    return args


def main(argv=None):
    from transformers import TextStreamer

    args = parse_args(argv)
    perf = PerfTracker.create(enabled=True)
    with perf.scope("llm.init"):
        model = LingRuntime(args, perf)
    print(f"Q: {args.question}\nA: ", end="", flush=True)
    streamer = TextStreamer(model.tokenizer, skip_special_tokens=True)
    model.generate(args.question, args.system_prompt, streamer=streamer)
    perf.print_summary()


if __name__ == "__main__":
    main()
