# Copyright (c) 2026 HOUMO AI
#
# File: token_argmax.py
# Description:
#   Export, compose, or validate the standalone block_offset_i16 token-argmax
#   graph (Scheme B).  One script, dispatch on ``--action``.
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

"""Export, compose, or validate a standalone block_offset_i16 token argmax graph."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence, Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, helper

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

VARIANT = "block_offset_i16"
DEFAULT_OUTPUT_ROOT = "imodelzoo/output/xh2/token_argmax_block_offset_i16_repro"
OUTPUT_NAMES = ("token_inv_block", "token_inv_offset")
DEFAULT_ARGMAX_INPUT = "logits"
DEFAULT_LOGITS_OUTPUT = "logits"
DEFAULT_HMM_NAME = "token_argmax_block_offset_i16"


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# export: build a standalone block_offset_i16 argmax ONNX
# ---------------------------------------------------------------------------


class BlockOffsetI16(nn.Module):
    """Return a lossless int16 block/offset encoding of argmax(logits)."""

    def __init__(self, vocab_size: int, block_size: int, batch_size: int, seq_len: int) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if vocab_size % block_size != 0:
            raise ValueError(
                f"vocab_size={vocab_size} must be divisible by block_size={block_size}"
            )

        num_blocks = vocab_size // block_size
        if num_blocks > 32768 or block_size > 32768:
            raise ValueError(
                "block_offset_i16 requires num_blocks and block_size to fit signed int16"
            )

        from xhquant import nn as xhnn

        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.num_blocks = int(num_blocks)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)

        inv_block = (num_blocks - 1 - torch.arange(num_blocks, dtype=torch.int16)).view(
            1, 1, num_blocks, 1
        )
        inv_block = inv_block.expand(batch_size, seq_len, num_blocks, block_size).contiguous()
        inv_offset = (block_size - 1 - torch.arange(block_size, dtype=torch.int16)).view(
            1, 1, 1, block_size
        )
        inv_offset = inv_offset.expand(batch_size, seq_len, num_blocks, block_size).contiguous()

        self.register_buffer("inv_block", inv_block, persistent=False)
        self.register_buffer("inv_offset", inv_offset, persistent=False)
        self.register_buffer("zero_i16", torch.tensor(0, dtype=torch.int16), persistent=False)

        self.reduce_logits = xhnn.ReduceMax(dim=[2, 3], keepdim=True)
        self.reduce_ids = xhnn.ReduceMax(dim=[2, 3], keepdim=False)
        self.equal = xhnn.Equal()
        self.where = xhnn.Where()
        self.logical_and = xhnn.And()

    def forward(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits4 = logits.reshape(logits.shape[0], logits.shape[1], self.num_blocks, self.block_size)
        max_value = self.reduce_logits(logits4)
        is_max = self.equal(logits4, max_value)

        block_values = self.where(is_max, self.inv_block, self.zero_i16)
        winner_inv_block = self.reduce_ids(block_values).to(torch.int16)

        winner_block = winner_inv_block.reshape(logits4.shape[0], logits4.shape[1], 1, 1)
        block_mask = self.equal(self.inv_block, winner_block)
        winner_pos_mask = self.logical_and(is_max, block_mask)

        offset_values = self.where(winner_pos_mask, self.inv_offset, self.zero_i16)
        winner_inv_offset = self.reduce_ids(offset_values).to(torch.int16)
        return winner_inv_block, winner_inv_offset


def _export_resolve_output_onnx(args: argparse.Namespace) -> Path:
    if args.output_onnx:
        return Path(args.output_onnx)
    return Path(args.output_root) / args.timestamp / "argmax.onnx"


def _export_make_logits(args: argparse.Namespace, device: str) -> torch.Tensor:
    shape = (args.batch_size, args.seq_len, args.vocab_size)
    return torch.randn(shape, dtype=torch.float16, device=device)


def _export_reconstruct_from_block_offset(
    inv_block: torch.Tensor,
    inv_offset: torch.Tensor,
    *,
    num_blocks: int,
    block_size: int,
) -> torch.Tensor:
    block = num_blocks - 1 - inv_block.to(torch.int32)
    offset = block_size - 1 - inv_offset.to(torch.int32)
    return block * block_size + offset


def _export_check_eager(
    module: nn.Module,
    vocab_size: int,
    block_size: int,
    batch_size: int,
    seq_len: int,
) -> None:
    logits = torch.full((batch_size, seq_len, vocab_size), -3.0, dtype=torch.float16)
    first_winner = min(7, vocab_size - 1)
    second_winner = min(block_size + 3, vocab_size - 1)
    logits[:, :, first_winner] = 5.0
    logits[:, :, second_winner] = 5.0
    expected = torch.argmax(logits.to(dtype=torch.float32), dim=-1)

    with torch.no_grad():
        inv_block, inv_offset = module(logits)

    actual = _export_reconstruct_from_block_offset(
        inv_block,
        inv_offset,
        num_blocks=vocab_size // block_size,
        block_size=block_size,
    )
    if not torch.equal(actual.cpu(), expected.cpu()):
        raise AssertionError(
            f"{VARIANT} eager mismatch: expected={expected.tolist()}, actual={actual.tolist()}"
        )
    dtypes = (inv_block.dtype, inv_offset.dtype)
    print(f"[eager-ok] {VARIANT}: token={int(actual.reshape(-1)[0])}, output_dtypes={dtypes}")


def _export_inspect_onnx(path: Path) -> tuple[list[tuple[str, str, list[int | str]]], list[tuple[str, str, list[int | str]]]]:
    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)

    def value_infos(values: Sequence) -> list[tuple[str, str, list[int | str]]]:
        infos: list[tuple[str, str, list[int | str]]] = []
        for value_info in values:
            tensor_type = value_info.type.tensor_type
            dtype = TensorProto.DataType.Name(tensor_type.elem_type)
            shape: list[int | str] = []
            for dim in tensor_type.shape.dim:
                shape.append(dim.dim_value if dim.dim_value else dim.dim_param)
            infos.append((value_info.name, dtype, shape))
        return infos

    return value_infos(model.graph.input), value_infos(model.graph.output)


def action_export(args: argparse.Namespace) -> Path:
    from xhquant.api import to_export_graph, to_export_hmonnx_v2, to_quant_graph
    from xhquant.frontend.convert import to_frontend_graph
    from xhquant.utils import ConfigDict

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warn] exporting/calibrating fp16 argmax on CPU; use CUDA if tracing fails")

    torch.manual_seed(args.seed)
    module = BlockOffsetI16(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    ).eval().to(device)
    if args.check_eager:
        _export_check_eager(
            module.to("cpu"),
            args.vocab_size,
            args.block_size,
            args.batch_size,
            args.seq_len,
        )
        module.to(device)

    logits = _export_make_logits(args, device)
    example_input = [logits]

    frontend_model = to_frontend_graph(module, "TorchFX", example_input)
    quant_cfg = ConfigDict({"quant_type": args.quant_type})
    quanted_model = to_quant_graph(frontend_model, args.chip_arch, quant_cfg)
    quanted_model.fixed()

    quanted_model.to("cpu")
    export_dummy = [logits.to("cpu")]
    exported_model = to_export_graph(quanted_model, export_dummy)
    export_cfg = {
        "input_names": ["logits"],
        "output_names": list(OUTPUT_NAMES),
    }

    output_onnx = _export_resolve_output_onnx(args)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    final_path = to_export_hmonnx_v2(
        exported_model,
        export_dummy,
        str(output_onnx),
        export_cfg,
        normalize_onnx_name=False,
    )
    final_path = Path(final_path)

    inputs, outputs = _export_inspect_onnx(final_path)
    for name, dtype, shape in inputs:
        print(f"[onnx-input] {name} dtype={dtype} shape={shape}")
    for name, dtype, shape in outputs:
        print(f"[onnx-output] {name} dtype={dtype} shape={shape}")
    return final_path


# ---------------------------------------------------------------------------
# compose machinery
# ---------------------------------------------------------------------------


def _compose_shape_of_value(value_info: onnx.ValueInfoProto) -> list[int | str]:
    tensor_type = value_info.type.tensor_type
    shape: list[int | str] = []
    for dim in tensor_type.shape.dim:
        shape.append(dim.dim_value if dim.dim_value else dim.dim_param)
    return shape


def _compose_dtype_of_value(value_info: onnx.ValueInfoProto) -> int:
    return int(value_info.type.tensor_type.elem_type)


def _compose_find_value_info(
    values: Iterable[onnx.ValueInfoProto],
    name: str,
) -> onnx.ValueInfoProto | None:
    for value in values:
        if value.name == name:
            return value
    return None


def _compose_find_graph_output(model: onnx.ModelProto, name: str) -> onnx.ValueInfoProto:
    value = _compose_find_value_info(model.graph.output, name)
    if value is None:
        raise ValueError(f"base graph output {name!r} not found")
    return value


def _compose_find_graph_input(model: onnx.ModelProto, name: str) -> onnx.ValueInfoProto:
    value = _compose_find_value_info(model.graph.input, name)
    if value is None:
        raise ValueError(f"argmax graph input {name!r} not found")
    return value


def _compose_all_graph_names(model: onnx.ModelProto) -> set[str]:
    names: set[str] = set()
    for collection in (model.graph.input, model.graph.output, model.graph.value_info):
        names.update(value.name for value in collection)
    names.update(init.name for init in model.graph.initializer)
    for node in model.graph.node:
        if node.name:
            names.add(node.name)
        names.update(name for name in node.input if name)
        names.update(name for name in node.output if name)
    return names


def _compose_ensure_opset(base: onnx.ModelProto, argmax: onnx.ModelProto) -> None:
    versions = {opset.domain: int(opset.version) for opset in base.opset_import}
    for argmax_opset in argmax.opset_import:
        domain = argmax_opset.domain
        version = int(argmax_opset.version)
        if domain not in versions:
            base.opset_import.append(helper.make_operatorsetid(domain, version))
            versions[domain] = version
        elif versions[domain] < version:
            for base_opset in base.opset_import:
                if base_opset.domain == domain:
                    base_opset.version = version
                    versions[domain] = version
                    break


def _compose_shapes_compatible(
    base_shape: Sequence[int | str],
    argmax_shape: Sequence[int | str],
) -> bool:
    if len(base_shape) != len(argmax_shape):
        return False
    for base_dim, argmax_dim in zip(base_shape, argmax_shape):
        if isinstance(base_dim, int) and isinstance(argmax_dim, int) and base_dim != argmax_dim:
            return False
    return True


def _compose_validate_argmax_input(
    base_logits: onnx.ValueInfoProto,
    argmax_input: onnx.ValueInfoProto,
) -> None:
    base_dtype = _compose_dtype_of_value(base_logits)
    argmax_dtype = _compose_dtype_of_value(argmax_input)
    if base_dtype != argmax_dtype:
        raise ValueError(
            "argmax input dtype mismatch: "
            f"base={TensorProto.DataType.Name(base_dtype)}, "
            f"argmax={TensorProto.DataType.Name(argmax_dtype)}"
        )

    base_shape = _compose_shape_of_value(base_logits)
    argmax_shape = _compose_shape_of_value(argmax_input)
    if not _compose_shapes_compatible(base_shape, argmax_shape):
        raise ValueError(
            f"argmax input shape mismatch: base logits shape={base_shape}, "
            f"argmax logits shape={argmax_shape}"
        )


def _compose_output_names(
    argmax_outputs: Sequence[onnx.ValueInfoProto],
    output_prefix: str | None,
    explicit_names: Sequence[str] | None,
) -> list[str]:
    if len(argmax_outputs) != 2:
        raise ValueError("block_offset_i16 argmax must expose exactly two outputs")
    if explicit_names:
        if len(explicit_names) != len(argmax_outputs):
            raise ValueError(
                f"--output-names count={len(explicit_names)} does not match "
                f"argmax outputs count={len(argmax_outputs)}"
            )
        return list(explicit_names)
    if output_prefix:
        return [f"{output_prefix}_inv_block", f"{output_prefix}_inv_offset"]
    return [output.name for output in argmax_outputs]


def _compose_prefixed(prefix: str, name: str) -> str:
    return f"{prefix}__{name}"


def _compose_make_name_map(
    argmax: onnx.ModelProto,
    *,
    argmax_input_name: str,
    base_logits_name: str,
    argmax_output_names: Sequence[str],
    composed_output_names: Sequence[str],
    name_prefix: str,
) -> dict[str, str]:
    mapping: dict[str, str] = {argmax_input_name: base_logits_name}
    mapping.update(zip(argmax_output_names, composed_output_names))

    def add(name: str) -> None:
        if not name or name in mapping:
            return
        mapping[name] = _compose_prefixed(name_prefix, name)

    for init in argmax.graph.initializer:
        add(init.name)
    for value in argmax.graph.value_info:
        add(value.name)
    for node in argmax.graph.node:
        for name in node.input:
            add(name)
        for name in node.output:
            add(name)
    return mapping


def _compose_copy_argmax_initializers(
    base: onnx.ModelProto,
    argmax: onnx.ModelProto,
    name_map: dict[str, str],
    existing_names: set[str],
) -> None:
    for init in argmax.graph.initializer:
        copied = copy.deepcopy(init)
        copied.name = name_map[init.name]
        if copied.name in existing_names:
            raise ValueError(f"composed initializer name conflict: {copied.name}")
        base.graph.initializer.append(copied)
        existing_names.add(copied.name)


def _compose_copy_argmax_nodes(
    base: onnx.ModelProto,
    argmax: onnx.ModelProto,
    name_map: dict[str, str],
    node_prefix: str,
    existing_names: set[str],
) -> None:
    for node in argmax.graph.node:
        copied = copy.deepcopy(node)
        if copied.name:
            copied.name = _compose_prefixed(node_prefix, copied.name)
            if copied.name in existing_names:
                raise ValueError(f"composed node name conflict: {copied.name}")
            existing_names.add(copied.name)
        copied.input[:] = [name_map.get(name, name) for name in copied.input]
        copied.output[:] = [name_map.get(name, name) for name in copied.output]
        for output_name in copied.output:
            if output_name in existing_names:
                raise ValueError(f"composed tensor name conflict: {output_name}")
            existing_names.add(output_name)
        base.graph.node.append(copied)


def _compose_copy_argmax_value_info(
    base: onnx.ModelProto,
    argmax: onnx.ModelProto,
    name_map: dict[str, str],
    *,
    skip_names: set[str],
) -> None:
    existing = {
        value.name
        for collection in (base.graph.input, base.graph.output, base.graph.value_info)
        for value in collection
    }
    for value in list(argmax.graph.value_info) + list(argmax.graph.input):
        if value.name in skip_names:
            continue
        copied = copy.deepcopy(value)
        copied.name = name_map.get(copied.name, copied.name)
        if copied.name not in existing:
            base.graph.value_info.append(copied)
            existing.add(copied.name)


def _compose_argmax_output_value_infos(
    argmax_outputs: Sequence[onnx.ValueInfoProto],
    output_names: Sequence[str],
) -> list[onnx.ValueInfoProto]:
    outputs: list[onnx.ValueInfoProto] = []
    for argmax_output, output_name in zip(argmax_outputs, output_names):
        copied = copy.deepcopy(argmax_output)
        copied.name = output_name
        outputs.append(copied)
    return outputs


def _compose_replace_logits_output(
    base: onnx.ModelProto,
    *,
    logits_name: str,
    argmax_outputs: Sequence[onnx.ValueInfoProto],
    keep_logits_output: bool,
) -> None:
    outputs: list[onnx.ValueInfoProto] = []
    replaced = False
    for output in base.graph.output:
        if output.name == logits_name:
            if keep_logits_output:
                outputs.append(output)
            outputs.extend(argmax_outputs)
            replaced = True
        else:
            outputs.append(output)
    if not replaced:
        raise ValueError(f"base graph output {logits_name!r} not found")
    del base.graph.output[:]
    base.graph.output.extend(outputs)


def _compose_add_logits_value_info_if_removed(
    base: onnx.ModelProto,
    logits_info: onnx.ValueInfoProto,
    keep_logits_output: bool,
) -> None:
    if keep_logits_output:
        return
    existing = {
        value.name
        for collection in (base.graph.input, base.graph.output, base.graph.value_info)
        for value in collection
    }
    if logits_info.name not in existing:
        base.graph.value_info.append(copy.deepcopy(logits_info))


def _compose_external_data_locations(model: onnx.ModelProto) -> set[str]:
    locations: set[str] = set()
    for init in model.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        for entry in init.external_data:
            if entry.key == "location":
                locations.add(entry.value)
    return locations


def _compose_rewrite_external_data_location(model: onnx.ModelProto, old: str, new: str) -> None:
    for init in model.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        for entry in init.external_data:
            if entry.key == "location" and entry.value == old:
                entry.value = new


def _compose_materialize_external_data(
    base_onnx: Path,
    output_onnx: Path,
    locations: Sequence[str],
    *,
    mode: str,
) -> None:
    if mode == "none":
        return
    for location in locations:
        src = (base_onnx.parent / location).resolve()
        dst = output_onnx.parent / location
        if not src.exists():
            raise FileNotFoundError(f"base external data not found: {src}")
        if dst.exists():
            if src.samefile(dst):
                continue
            if src.stat().st_size != dst.stat().st_size:
                raise FileExistsError(
                    f"external data destination exists with different size: {dst}"
                )
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if mode == "hardlink":
            try:
                os.link(src, dst)
            except OSError:
                os.symlink(src, dst)
        elif mode == "symlink":
            os.symlink(src, dst)
        elif mode == "copy":
            shutil.copy2(src, dst)
        else:
            raise ValueError(f"unsupported external data mode: {mode}")


def action_compose(args: argparse.Namespace) -> dict[str, object]:
    base_onnx = Path(args.base_onnx)
    argmax_onnx = Path(args.argmax_onnx)
    output_onnx = Path(args.output_onnx)

    base = onnx.load(str(base_onnx), load_external_data=False)
    argmax = onnx.load(str(argmax_onnx), load_external_data=False)

    base_logits = copy.deepcopy(_compose_find_graph_output(base, args.logits_output))
    argmax_input = _compose_find_graph_input(argmax, args.argmax_input)
    _compose_validate_argmax_input(base_logits, argmax_input)

    argmax_outputs = list(argmax.graph.output)
    argmax_output_names = [output.name for output in argmax_outputs]
    output_names = _compose_output_names(argmax_outputs, args.output_prefix, args.output_names)
    argmax_output_infos = _compose_argmax_output_value_infos(argmax_outputs, output_names)

    existing_names = _compose_all_graph_names(base)
    for output_name in output_names:
        if output_name in existing_names:
            raise ValueError(f"composed output name conflict: {output_name}")

    name_prefix = args.name_prefix or args.output_prefix or "token_argmax"
    name_map = _compose_make_name_map(
        argmax,
        argmax_input_name=args.argmax_input,
        base_logits_name=args.logits_output,
        argmax_output_names=argmax_output_names,
        composed_output_names=output_names,
        name_prefix=name_prefix,
    )

    _compose_ensure_opset(base, argmax)
    _compose_copy_argmax_initializers(base, argmax, name_map, existing_names)
    _compose_copy_argmax_nodes(base, argmax, name_map, name_prefix, existing_names)
    _compose_copy_argmax_value_info(
        base,
        argmax,
        name_map,
        skip_names={args.argmax_input, *argmax_output_names},
    )
    _compose_replace_logits_output(
        base,
        logits_name=args.logits_output,
        argmax_outputs=argmax_output_infos,
        keep_logits_output=args.keep_logits_output,
    )
    _compose_add_logits_value_info_if_removed(base, base_logits, args.keep_logits_output)

    external_locations = sorted(_compose_external_data_locations(base))
    if args.external_data_location:
        if len(external_locations) != 1:
            raise ValueError(
                "--external-data-location requires exactly one base external data file, "
                f"found {external_locations}"
            )
        old_location = external_locations[0]
        _compose_rewrite_external_data_location(base, old_location, args.external_data_location)
        external_locations = [args.external_data_location]
        source_locations = [old_location]
    else:
        source_locations = external_locations

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    output_onnx.unlink(missing_ok=True)
    onnx.save_model(base, str(output_onnx))

    if args.external_data_location:
        for old_location, new_location in zip(source_locations, external_locations):
            src = (base_onnx.parent / old_location).resolve()
            dst = output_onnx.parent / new_location
            if args.external_data_mode == "none":
                continue
            if dst.exists():
                if src.samefile(dst):
                    continue
                if src.stat().st_size != dst.stat().st_size:
                    raise FileExistsError(
                        f"external data destination exists with different size: {dst}"
                    )
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if args.external_data_mode == "hardlink":
                try:
                    os.link(src, dst)
                except OSError:
                    os.symlink(src, dst)
            elif args.external_data_mode == "symlink":
                os.symlink(src, dst)
            elif args.external_data_mode == "copy":
                shutil.copy2(src, dst)
            else:
                raise ValueError(f"unsupported external data mode: {args.external_data_mode}")
    else:
        _compose_materialize_external_data(
            base_onnx,
            output_onnx,
            external_locations,
            mode=args.external_data_mode,
        )

    if not args.skip_checker and args.external_data_mode != "none":
        onnx.checker.check_model(str(output_onnx))

    summary = {
        "variant": VARIANT,
        "base_onnx": str(base_onnx),
        "argmax_onnx": str(argmax_onnx),
        "output_onnx": str(output_onnx),
        "logits_output": args.logits_output,
        "argmax_input": args.argmax_input,
        "keep_logits_output": bool(args.keep_logits_output),
        "argmax_outputs": output_names,
        "external_data": external_locations,
        "external_data_mode": args.external_data_mode,
    }
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# validate machinery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogitsCase:
    name: str
    logits: np.ndarray


def _validate_to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _validate_resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    return Path(args.output_root) / args.timestamp / "standalone"


def _validate_resolve_hmm_path(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.argmax_hmm:
        return Path(args.argmax_hmm)
    return output_dir / f"{args.hmm_name}.hmm"


def _validate_check_shape_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if args.vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if args.block_size <= 0:
        raise ValueError("block_size must be positive")
    if args.vocab_size % args.block_size != 0:
        raise ValueError(
            f"vocab_size={args.vocab_size} must be divisible by block_size={args.block_size}"
        )
    num_blocks = args.vocab_size // args.block_size
    if num_blocks > 32768 or args.block_size > 32768:
        raise ValueError(
            "block_offset_i16 requires num_blocks and block_size to fit signed int16"
        )


def _validate_make_empty_logits(batch: int, seq_len: int, vocab_size: int) -> np.ndarray:
    return np.full((batch, seq_len, vocab_size), -3.0, dtype=np.float16)


def _validate_set_winner(logits: np.ndarray, token_id: int, value: float = 5.0) -> None:
    logits[:, :, int(token_id)] = np.float16(value)


def _validate_make_single_winner_case(
    name: str,
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    token_id: int,
) -> LogitsCase:
    logits = _validate_make_empty_logits(batch_size, seq_len, vocab_size)
    _validate_set_winner(logits, token_id)
    return LogitsCase(name=name, logits=logits)


def _validate_build_cases(args: argparse.Namespace) -> list[LogitsCase]:
    rng = np.random.default_rng(args.seed)
    cases: list[LogitsCase] = []

    random_logits = rng.standard_normal(
        (args.batch_size, args.seq_len, args.vocab_size), dtype=np.float32
    ).astype(np.float16)
    cases.append(LogitsCase(name="random", logits=random_logits))

    tie_logits = _validate_make_empty_logits(args.batch_size, args.seq_len, args.vocab_size)
    first_winner = min(7, args.vocab_size - 1)
    second_winner = min(args.block_size + 3, args.vocab_size - 1)
    tie_logits[:, :, first_winner] = np.float16(5.0)
    tie_logits[:, :, second_winner] = np.float16(5.0)
    cases.append(LogitsCase(name="tie_first_index", logits=tie_logits))

    boundary_tokens = [
        ("winner_token_0", 0),
        ("winner_token_block_size_minus_1", min(args.block_size - 1, args.vocab_size - 1)),
        ("winner_token_block_size", min(args.block_size, args.vocab_size - 1)),
        ("winner_token_vocab_minus_1", args.vocab_size - 1),
    ]
    dtype_boundary_tokens = [
        ("winner_token_i16_max", 32767),
        ("winner_token_i16_overflow", 32768),
        ("winner_token_u16_max", 65535),
        ("winner_token_u16_wrap", 65536),
        ("winner_token_i17_max", 131071),
        ("winner_token_i17_wrap", 131072),
    ]
    boundary_tokens.extend(
        (name, token_id) for name, token_id in dtype_boundary_tokens if token_id < args.vocab_size
    )
    for name, token_id in boundary_tokens:
        cases.append(
            _validate_make_single_winner_case(
                name,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                vocab_size=args.vocab_size,
                token_id=token_id,
            )
        )

    if args.seq_len > 1:
        multi_logits = _validate_make_empty_logits(args.batch_size, args.seq_len, args.vocab_size)
        for seq_idx in range(args.seq_len):
            token_id = (seq_idx * max(1, args.block_size // 2) + 3) % args.vocab_size
            multi_logits[:, seq_idx, token_id] = np.float16(5.0)
        cases.append(LogitsCase(name="multi_position_winners", logits=multi_logits))

    return cases


def _validate_expected_argmax(logits: np.ndarray) -> np.ndarray:
    values = logits.astype(np.float32, copy=False)
    return np.argmax(values, axis=-1).astype(np.int32)


def _validate_rebuild_block_offset(
    inv_block: np.ndarray,
    inv_offset: np.ndarray,
    *,
    vocab_size: int,
    block_size: int,
) -> np.ndarray:
    num_blocks = vocab_size // block_size
    block = num_blocks - 1 - inv_block.astype(np.int32)
    offset = block_size - 1 - inv_offset.astype(np.int32)
    token_ids = block * block_size + offset
    if np.any(token_ids < 0) or np.any(token_ids >= vocab_size):
        raise ValueError(f"rebuilt token ids out of range: {token_ids}")
    return token_ids.astype(np.int32)


def _validate_load_hmm(hmm_path: Path, device_id: int):
    import tcim_lite as tcim

    weight_manager = tcim.runtime.WeightManager(device_id)
    return tcim.runtime.load(str(hmm_path), option=tcim.runtime.Option(weight_manager))


def _validate_model_input_names(model) -> list[str]:
    return [model.get_input_name(index) for index in range(model.get_num_inputs())]


def _validate_model_output_names(model) -> list[str]:
    return [model.get_output_name(index) for index in range(model.get_num_outputs())]


def _validate_run_case(model, args: argparse.Namespace, case: LogitsCase) -> dict[str, Any]:
    input_names = _validate_model_input_names(model)
    output_names = _validate_model_output_names(model)
    if args.input_name not in input_names:
        raise ValueError(f"input {args.input_name!r} not found in HMM inputs: {input_names}")

    model.set_input(args.input_name, case.logits)
    model.run(sync=False)
    model.sync()

    expected = _validate_expected_argmax(case.logits)
    outputs = {name: _validate_to_numpy(model.get_output(name)) for name in output_names}
    if args.inv_block_output not in outputs or args.inv_offset_output not in outputs:
        raise ValueError(
            "block-offset outputs not found: "
            f"required=({args.inv_block_output}, {args.inv_offset_output}), "
            f"available={output_names}"
        )

    actual = _validate_rebuild_block_offset(
        outputs[args.inv_block_output],
        outputs[args.inv_offset_output],
        vocab_size=args.vocab_size,
        block_size=args.block_size,
    ).reshape(expected.shape)

    passed = bool(np.array_equal(actual, expected))
    mismatches = np.argwhere(actual != expected)
    first_mismatch = None
    if mismatches.size:
        index = tuple(int(item) for item in mismatches[0])
        first_mismatch = {
            "index": list(index),
            "expected": int(expected[index]),
            "actual": int(actual[index]),
        }

    return {
        "name": case.name,
        "passed": passed,
        "expected_shape": list(expected.shape),
        "actual_shape": list(actual.shape),
        "first_expected": int(expected.reshape(-1)[0]),
        "first_actual": int(actual.reshape(-1)[0]),
        "mismatch_count": int(mismatches.shape[0]),
        "first_mismatch": first_mismatch,
    }


def action_validate_compile(args: argparse.Namespace, output_dir: Path, hmm_path: Path) -> Path:
    if not args.argmax_onnx:
        raise ValueError("--argmax-onnx is required when --compile is set")
    import tcim

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir) if args.work_dir else output_dir / "tcim" / args.hmm_name
    custom_msg = {
        "token_argmax": args.hmm_name,
        "variant": VARIANT,
        "vocab_size": args.vocab_size,
        "block_size": args.block_size,
    }
    tcim.build_from_hmonnx(
        args.argmax_onnx,
        output_name=args.hmm_name,
        ncore=args.ncore,
        target=args.target,
        output_dir=str(output_dir),
        work_dir=str(work_dir),
        llm_opt=args.llm_opt,
        j=args.parallel_jobs,
        custom_msg=json.dumps(custom_msg, ensure_ascii=False),
    )
    if not hmm_path.exists():
        raise FileNotFoundError(f"expected compiled HMM not found: {hmm_path}")
    return hmm_path


def _validate_write_reports(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_json = output_dir / "result.json"
    report_md = output_dir / "report.md"
    result_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# block_offset_i16 Token Argmax Standalone Validation",
        "",
        f"- variant: `{result['variant']}`",
        f"- status: `{result['status']}`",
        f"- passed: `{result['passed']}`",
        f"- argmax_onnx: `{result.get('argmax_onnx')}`",
        f"- argmax_hmm: `{result.get('argmax_hmm')}`",
        f"- logits_shape: `{result['logits_shape']}`",
        "",
        "| case | passed | first expected | first actual | mismatches |",
        "|------|--------|----------------|--------------|------------|",
    ]
    for case in result["cases"]:
        lines.append(
            "| {name} | {passed} | {expected} | {actual} | {mismatches} |".format(
                name=case["name"],
                passed=case["passed"],
                expected=case["first_expected"],
                actual=case["first_actual"],
                mismatches=case["mismatch_count"],
            )
        )
    lines.append("")
    report_md.write_text("\n".join(lines))


def action_validate(args: argparse.Namespace) -> dict[str, Any]:
    _validate_check_shape_args(args)
    output_dir = _validate_resolve_output_dir(args)
    hmm_path = _validate_resolve_hmm_path(args, output_dir)

    if args.compile:
        hmm_path = action_validate_compile(args, output_dir, hmm_path)
    if not hmm_path.exists():
        raise FileNotFoundError(f"argmax HMM not found: {hmm_path}")

    if args.compile_only:
        result = {
            "variant": VARIANT,
            "status": "compiled_only",
            "passed": None,
            "argmax_onnx": str(args.argmax_onnx) if args.argmax_onnx else None,
            "argmax_hmm": str(hmm_path),
            "logits_shape": [args.batch_size, args.seq_len, args.vocab_size],
            "block_size": args.block_size,
            "cases": [],
            "input_name": args.input_name,
            "outputs": {
                "inv_block": args.inv_block_output,
                "inv_offset": args.inv_offset_output,
            },
        }
        _validate_write_reports(result, output_dir)
        return result

    model = _validate_load_hmm(hmm_path, args.device_id)
    case_results = [_validate_run_case(model, args, case) for case in _validate_build_cases(args)]
    passed = all(case["passed"] for case in case_results)

    result = {
        "variant": VARIANT,
        "status": "validated",
        "passed": passed,
        "argmax_onnx": str(args.argmax_onnx) if args.argmax_onnx else None,
        "argmax_hmm": str(hmm_path),
        "logits_shape": [args.batch_size, args.seq_len, args.vocab_size],
        "block_size": args.block_size,
        "cases": case_results,
        "input_name": args.input_name,
        "outputs": {
            "inv_block": args.inv_block_output,
            "inv_offset": args.inv_offset_output,
        },
    }
    _validate_write_reports(result, output_dir)
    return result


# ---------------------------------------------------------------------------
# unified CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export / compose / validate the standalone block_offset_i16 token-argmax graph"
    )
    parser.add_argument(
        "--action",
        required=True,
        choices=("export", "compose", "validate"),
        help="which token-argmax step to run",
    )
    # common
    parser.add_argument("--vocab-size", type=int, default=248320)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--timestamp", default=_timestamp())

    # export
    parser.add_argument("--output-onnx", default=None, help="export: output argmax ONNX path")
    parser.add_argument("--chip-arch", default="XH2a")
    parser.add_argument("--quant-type", default="w8a8h1_sefp")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-check-eager", dest="check_eager", action="store_false")
    parser.set_defaults(check_eager=True)

    # compose
    parser.add_argument("--base-onnx", default=None, help="compose: base ONNX to fuse into")
    parser.add_argument("--argmax-onnx", default=None, help="compose/validate: argmax ONNX")
    parser.add_argument("--logits-output", default=DEFAULT_LOGITS_OUTPUT)
    parser.add_argument("--argmax-input", default=DEFAULT_ARGMAX_INPUT)
    parser.add_argument("--output-prefix", default=None, help="compose: ABI output prefix")
    parser.add_argument(
        "--output-names", nargs="+", default=None, help="compose: explicit output names"
    )
    parser.add_argument("--name-prefix", default=None, help="compose: internal prefix")
    parser.add_argument("--keep-logits-output", action="store_true")
    parser.add_argument("--external-data-location", default=None)
    parser.add_argument(
        "--external-data-mode",
        default="hardlink",
        choices=("hardlink", "symlink", "copy", "none"),
    )
    parser.add_argument("--skip-checker", action="store_true")
    parser.add_argument("--summary-json", default=None)

    # validate
    parser.add_argument("--argmax-hmm", default=None, help="validate: compiled HMM path")
    parser.add_argument("--compile", action="store_true", help="validate: compile argmax-onnx")
    parser.add_argument("--compile-only", action="store_true", help="validate: compile/record only")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--hmm-name", default=DEFAULT_HMM_NAME)
    parser.add_argument("--input-name", default="logits")
    parser.add_argument("--inv-block-output", default="token_inv_block")
    parser.add_argument("--inv-offset-output", default="token_inv_offset")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--target", default="xh2")
    parser.add_argument("--ncore", type=int, default=2)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    parser.add_argument("--llm-opt", action="store_true")
    parser.add_argument("--work-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.action == "export":
        output = action_export(args)
        print(f"[done] export: {output}")
    elif args.action == "compose":
        summary = action_compose(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.action == "validate":
        result = action_validate(args)
        print(f"[done] passed={result['passed']} argmax_hmm={result['argmax_hmm']}")


if __name__ == "__main__":
    main()
