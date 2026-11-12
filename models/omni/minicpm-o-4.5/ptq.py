#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   GPTQ-quantize the MiniCPM-o-4.5 LLM and export offline or stream HMONNX artifacts.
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
import importlib.metadata
import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path


def _register_source_gptqmodel_metadata() -> None:
	"""Expose package metadata for a gptqmodel imported from source via PYTHONPATH.

	env.sh puts hmodel/gptqmodel on PYTHONPATH without installing it, so there is no
	dist-info/egg-info. transformers' is_gptqmodel_available() and the GPTQ quantizer
	rely on importlib.metadata.version("gptqmodel") and would treat it as missing.
	Must run before transformers is imported (it caches availability at import time).
	"""
	try:
		importlib.metadata.version("gptqmodel")
		return  # properly installed, nothing to do
	except importlib.metadata.PackageNotFoundError:
		pass
	spec = importlib.util.find_spec("gptqmodel")
	if spec is None or not spec.submodule_search_locations:
		return
	pkg_dir = Path(next(iter(spec.submodule_search_locations)))
	version = "0.0.0"
	version_file = pkg_dir / "version.py"
	if version_file.is_file():
		match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", version_file.read_text())
		if match:
			version = match.group(1)
	metadata_text = f"Metadata-Version: 2.1\nName: gptqmodel\nVersion: {version}\n"

	class _SourceGPTQModelDistribution(importlib.metadata.Distribution):
		def read_text(self, filename):
			return metadata_text if filename in ("METADATA", "PKG-INFO") else None

		def locate_file(self, path):
			return pkg_dir.parent / path

	class _SourceGPTQModelFinder(importlib.metadata.DistributionFinder):
		def find_spec(self, *args, **kwargs):
			return None

		def find_distributions(self, context=importlib.metadata.DistributionFinder.Context()):
			name = context.name
			if name is None or name.replace("-", "_").lower() == "gptqmodel":
				return iter([_SourceGPTQModelDistribution()])
			return iter(())

	sys.meta_path.append(_SourceGPTQModelFinder())


_register_source_gptqmodel_metadata()

from hmatc.utils.utils import first_not_none, get_model_configs  # noqa: E402

HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
assert HOUMO_TARGET == "xh2", f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = str(SCRIPT_DIR / "config.yaml")


def find_configs_merak_dir() -> Path:
	spec = importlib.util.find_spec("xhmodel_merak")
	if spec is None or not spec.submodule_search_locations:
		raise FileNotFoundError("Python package xhmodel_merak not found; source env.sh first")
	return Path(next(iter(spec.submodule_search_locations))).parent / "configs_merak"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="MiniCPM-o-4.5 GPTQ/export workflow")
	parser.add_argument("--config_path", type=str, default=DEFAULT_CONFIG_PATH)
	parser.add_argument("--model_name", "--model-name", type=str, default=None)
	parser.add_argument("--model_size", "--model-size", type=str, default=None)
	parser.add_argument("--model_dir", "--model-dir", type=str, default=None,
						help="Original full multimodal HF model, also required for export-only")
	parser.add_argument("--quant_config_path", "--quant-config-path", type=str, default=None,
						help="Explicit Merak workflow YAML")
	parser.add_argument("--output_dir", "--output-dir", type=str,
						default=f"./output/{HOUMO_TARGET}/hmquant")
	parser.add_argument("--work_dir", "--work-dir", type=str, default="./work_dirs")
	parser.add_argument("--device", type=str, default="cuda")
	parser.add_argument("--export-from-quanted-model", action="store_true",
						help="Reuse the GPTQ LLM checkpoint without running quantization")
	parser.add_argument("--quanted_model_dir", "--quanted-model-dir", type=str, default=None,
						help="Existing GPTQ LLM checkpoint; defaults to work_dir/minicpm_o_4_5_quant/gptq_llm")
	parser.add_argument("--mode", "--export-mode", dest="export_mode", type=str,
						choices=("offline", "stream"), default="offline",
						help="offline for demo.py, stream for the full-duplex demo_stream.py")
	parser.add_argument("--overwrite", action="store_true",
						help="Replace the export directory; never delete model checkpoints")
	parser.add_argument("--dump-golden", action="store_true")
	parser.add_argument("--golden-mode", choices=("synthetic", "real"), default="real")
	parser.add_argument("--golden-video", type=str, default=None)
	parser.add_argument("--golden-audio", type=str, default=None)
	parser.add_argument("--golden-question", type=str, default="请简短描述视频内容。")
	parser.add_argument("--golden-max-new-tokens", type=int, default=32)
	args = parser.parse_args()

	default_size, default_name, configs = get_model_configs(args.config_path)
	args.model_name = first_not_none(args.model_name, default_name)
	args.model_size = first_not_none(args.model_size, default_size)
	if args.model_name not in configs or args.model_size not in configs[args.model_name]:
		parser.error(f"Unknown model configuration: {args.model_name}/{args.model_size}")
	config = configs[args.model_name][args.model_size]
	args.model_dir = str(Path(args.model_dir or SCRIPT_DIR / "MiniCPM-o-4_5").resolve())
	if args.quanted_model_dir and not args.export_from_quanted_model:
		parser.error("--quanted_model_dir requires --export-from-quanted-model")
	if args.quant_config_path is None:
		workflow_config = config["workflow_config"]
		args.quant_config_path = str(find_configs_merak_dir() / workflow_config)
	if not Path(args.quant_config_path).is_file():
		raise FileNotFoundError(f"Workflow config not found: {args.quant_config_path}")
	return args


def build_golden_request(args: argparse.Namespace) -> dict:
	if args.golden_mode == "synthetic":
		return {"mode": "synthetic"}
	request = {"mode": "real", "first_step_only": True,
			   "question": args.golden_question, "max_new_tokens": args.golden_max_new_tokens}
	if args.golden_video:
		request["video_sample"] = args.golden_video
	if args.golden_audio:
		request["audio_sample"] = args.golden_audio
	return request


def main() -> None:
	args = parse_args()
	from xhmodel_merak.workflows import AutoWorkflow
	from xhmodel_merak.xh_llm.workflows.result import QuantResult

	quant_dir = Path(args.work_dir).resolve() / "minicpm_o_4_5_quant"
	checkpoint = Path(args.quanted_model_dir or quant_dir / "gptq_llm").resolve()
	output = Path(args.output_dir).absolute()
	# An explicit overwrite must never remove an input checkpoint or workspace.
	for protected in (Path(args.model_dir), checkpoint, quant_dir):
		if output.resolve() == protected or output.resolve() in protected.parents:
			raise ValueError(f"Export output overlaps input/work directory: {output}")
	if output.is_symlink():
		raise ValueError(f"Export output must not be a symlink: {output}")
	if output.exists() and (not output.is_dir() or any(output.iterdir())) and not args.overwrite:
		raise FileExistsError(f"Export output exists: {output}; use --overwrite to replace it")
	if not (Path(args.model_dir) / "config.json").is_file():
		raise FileNotFoundError(f"Full multimodal model config.json not found: {args.model_dir}")
	if args.export_from_quanted_model and not (checkpoint / "config.json").is_file():
		raise FileNotFoundError(f"GPTQ LLM checkpoint config.json not found: {checkpoint}")

	workflow = AutoWorkflow.from_config(model_dir=args.model_dir, config_path=args.quant_config_path)
	overrides = {"export.mode": args.export_mode}
	if args.export_from_quanted_model:
		# GPTQ stores only host.llm. A non-skipped QuantResult tells export to
		# combine these packed weights with the original multimodal host.
		quant_result = QuantResult(raw_model_dir=args.model_dir, quanted_model_dir=str(checkpoint))
	else:
		quant_result = workflow.quant(output_dir=str(quant_dir), device=args.device,
									  config_overrides=overrides)
	print(f"quant_result: {quant_result}")
	if output.exists() and args.overwrite:
		shutil.rmtree(output)
	# MiniCPM exports all component directories and relative-path metadata at
	# this root. Do not move only hmquant_* children as standalone LLMs do.
	export_result = workflow.export(quant_result=quant_result, output_dir=str(output),
									device=args.device, config_overrides=overrides)
	print(f"export_result: {export_result}")
	if args.dump_golden:
		print(workflow.dump_golden(export_result=export_result, device=args.device,
								   input_messages=build_golden_request(args)))


if __name__ == "__main__":
	main()
