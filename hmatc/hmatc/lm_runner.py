# Copyright 2025 HOUMO AI
#
# File: lm_runner.py
# Description:
#   XH2 Large Model Execution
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
import copy
import glob
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path, PureWindowsPath

import yaml

import psutil
from .utils import logger

BUILD_DEFAULTS = {
    "flash_attention": 2,
    "llm_opt": True,
    "enable_common_subgraph": False,
    "ncore": 2,
    "ndevice": 1,
    "all_logits": False,
    "batch": 1,
    "device_kernel_split": 1,
    # None preserves the sequence length already encoded in the HMONNX graph.
    "prefill_chunk_length": None,
    "context_length": 2048,
    # None means unset; resolve to half of physical CPU cores at compile time.
    "parallel_jobs": None,
    "build_kwargs": {},
}


BUILD_COMPONENT_FIELDS = set(BUILD_DEFAULTS) | {"type", "enable_build"}
BUILD_COMPONENT_TYPES = {"hmonnx", "prefill", "decode"}

BUILD_BOOLEAN_FIELDS = {
    "llm_opt",
    "enable_common_subgraph",
    "all_logits",
}

BUILD_POSITIVE_INTEGER_FIELDS = {
    "ncore",
    "ndevice",
    "batch",
    "device_kernel_split",
}


def default_build_parallel_jobs():
    physical_cores = psutil.cpu_count(logical=False)
    if physical_cores is None or physical_cores < 1:
        physical_cores = 1
    return max(1, physical_cores // 2)


class XH2LmRunner(object):
    def __init__(self, cfg: dict):
        target = cfg.get("target") or os.environ.get("HOUMO_TARGET", "xh2")
        self.target = target
        save_dir = os.environ.get("HMATC_SAVE_DIR") or cfg.get("save_dir") or "./output"
        if not isinstance(save_dir, str) or not save_dir.strip():
            logger.fatal("save_dir must be a non-empty string")
        self.save_dir = os.path.join(save_dir, target)
        self.build_input_dir = os.environ.get("HMATC_BUILD_INPUT_DIR") or os.path.join(
            self.save_dir, "hmquant"
        )
        self.build_output_dir = (
            os.environ.get("HMATC_BUILD_OUTPUT_DIR") or self.save_dir
        )
        self.quant_output_dir = os.environ.get(
            "HMATC_QUANT_OUTPUT_DIR"
        ) or os.path.join(self.save_dir, "hmquant")
        self.quantized_output_dir = os.path.join(self.save_dir, "quantized_model")
        os.makedirs(self.save_dir, exist_ok=True)
        self.model_cfg = cfg.get("model")
        if not isinstance(self.model_cfg, dict):
            logger.fatal("model must be a mapping")
        if "model_type" in self.model_cfg:
            logger.fatal(
                "model.model_type is no longer supported; use model.model_dir "
                "for the raw model and model.quantized_model_dir for an "
                "existing quantized model"
            )
        legacy_model_fields = sorted(
            {"model_name", "model_size"} & self.model_cfg.keys()
        )
        if legacy_model_fields:
            logger.fatal(
                f"Unsupported model fields: {legacy_model_fields}; use "
                "model.model_id for xh2modelzoo identity"
            )

        self.model_id = self.model_cfg.get("model_id")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            logger.fatal("model.model_id must be a non-empty string")
        self.model_id = self.model_id.strip()
        self.resources_cfg = cfg.get("resources")
        self.resource_paths = []

        self.artifact_prefix = self.model_id

        self.model_dir = self.model_cfg.get("model_dir")
        self.quantized_model_dir = os.environ.get(
            "HMATC_QUANT_INPUT_DIR"
        ) or self.model_cfg.get("quantized_model_dir")
        self.quant_cfg = cfg.get("quant")
        self.build_cfg = cfg.get("build")
        self.build_components_cfg = {}
        self.lora_build_components = set()
        self.lora_component_roles = {}
        self._quant_config_validated = False
        self._build_config_validated = False

    def validate_quant_config(self):
        if self._quant_config_validated:
            return

        if not isinstance(self.model_dir, str) or not self.model_dir.strip():
            logger.fatal("model.model_dir must be a non-empty string")
        self.model_dir = os.path.abspath(os.path.expanduser(self.model_dir))
        if not os.path.isdir(self.model_dir):
            logger.fatal(f"Model directory does not exist: {self.model_dir}")

        if self.quantized_model_dir is not None:
            self.quantized_model_dir = self.normalize_model_directory(
                self.quantized_model_dir,
                "model.quantized_model_dir",
            )

        quant_cfg = self.quant_cfg
        if quant_cfg is None:
            quant_cfg = {}
        if not isinstance(quant_cfg, dict):
            logger.fatal("quant must be a mapping")
        self.quant_cfg = quant_cfg
        if (
            not isinstance(self.quant_output_dir, str)
            or not self.quant_output_dir.strip()
        ):
            logger.fatal("HMATC_QUANT_OUTPUT_DIR must be a non-empty string")
        self._quant_config_validated = True

    def validate_build_config(self):
        if self._build_config_validated:
            return

        build_cfg = self.build_cfg
        if build_cfg is None:
            build_cfg = {}
        if not isinstance(build_cfg, dict):
            logger.fatal("build must be a mapping")
        self.build_cfg = build_cfg
        self.validate_extra_build_kwargs(
            build_cfg.get("build_kwargs", {}), "build.build_kwargs"
        )

        components_cfg = self.build_cfg.get("components")
        if components_cfg is None:
            components_cfg = {}
        if not isinstance(components_cfg, dict):
            logger.fatal("build.components must be a mapping")
        for component_name, component_cfg in components_cfg.items():
            if not isinstance(component_name, str) or not component_name.strip():
                logger.fatal("build.components names must be non-empty strings")
            if not isinstance(component_cfg, dict):
                logger.fatal(f"build.components.{component_name} must be a mapping")
            self.validate_extra_build_kwargs(
                component_cfg.get("build_kwargs", {}),
                f"build.components.{component_name}.build_kwargs",
            )
        self.build_components_cfg = components_cfg
        self._build_config_validated = True

    @staticmethod
    def normalize_model_directory(value, config_name):
        if not isinstance(value, str) or not value.strip():
            logger.fatal(f"{config_name} must be a non-empty string")
        path = os.path.abspath(os.path.expanduser(value.strip()))
        if not os.path.isdir(path):
            logger.fatal(f"{config_name} must be an existing directory: {path}")
        return path

    @staticmethod
    def get_device():
        try:
            import torch
        except ImportError as exc:
            logger.fatal(f"Failed to import torch: {exc}")
        if torch.cuda.is_available():
            return "cuda:0"
        logger.warning(
            "CUDA is not available; quantization and export will run on CPU "
            "and may be very slow"
        )
        return "cpu"

    def quant(self, device=None):
        self.validate_quant_config()
        self.validate_quant_output_dir()

        try:
            from xhmodel_merak.model_build import (
                build_model,
                describe_model,
                list_models,
            )
        except ImportError as exc:
            logger.fatal(f"Failed to import xh2modelzoo unified build API: {exc}")

        model_id = self.model_id
        available_model_ids = {
            item["model_id"]
            for item in list_models()
            if isinstance(item, dict) and isinstance(item.get("model_id"), str)
        }
        if model_id not in available_model_ids:
            logger.fatal(
                f"Unsupported model {model_id!r}. Supported model IDs: "
                f"{sorted(available_model_ids)}"
            )

        parameters = describe_model(model_id)
        description = describe_model(model_id, full=True)
        request, runtime_mode = self.resolve_model_build_request(
            model_id,
            parameters,
            description,
            device or self.get_device(),
        )
        effective_method = request.get("quant_method")
        if "quant_method" not in request:
            methods = description.get("quant_methods", [])
            effective_method = methods[0] if methods else None
        if runtime_mode == "quantize_and_export" and effective_method == "autoround":
            self.configure_autoround_pythonpath()

        if "quant_output_dir" in request:
            self.validate_disjoint_output_paths(
                request["output_dir"],
                request["quant_output_dir"],
            )
        self.prepare_model_build_output(request["output_dir"])
        if "quant_output_dir" in request:
            self.prepare_model_build_output(request["quant_output_dir"])

        logger.info(
            f"Quantization stage started: model_id={model_id!r}, "
            f"mode={runtime_mode!r}, model_dir={self.model_dir!r}, "
            f"quantized_model_dir={self.quantized_model_dir!r}, "
            f"output={self.quant_output_dir!r}"
        )
        logger.info(
            "xh2modelzoo build_model request:\n"
            f"{json.dumps(request, indent=2, ensure_ascii=False, default=str)}"
        )
        try:
            result = build_model(**request)
        except Exception as exc:
            logger.fatal(
                f"xh2modelzoo build_model failed for {model_id!r}:\n"
                f"{self.format_xh2modelzoo_error(exc)}"
            )
        self.validate_model_build_output(result, request["output_dir"])
        self.cleanup_model_build_temporary_entries(request["output_dir"])
        if "quant_output_dir" in request:
            self.cleanup_model_build_temporary_entries(request["quant_output_dir"])

        logger.info(
            f"Quantization stage completed: artifacts={result.output_dir!r}, "
            f"quant_artifact={result.quant_artifact!r}, "
            f"method={result.quant_method!r}, "
            f"precision={result.precision.to_dict()!r}"
        )
        return result

    @staticmethod
    def validate_model_build_output(result, requested_output_dir):
        """Require xh2modelzoo to publish directly to the requested directory."""

        result_output_dir = getattr(result, "output_dir", None)
        if not isinstance(result_output_dir, str) or not result_output_dir.strip():
            logger.fatal("xh2modelzoo build_model returned no output directory")

        requested_path = os.path.realpath(
            os.path.abspath(os.path.expanduser(requested_output_dir))
        )
        result_path = os.path.realpath(
            os.path.abspath(os.path.expanduser(result_output_dir.strip()))
        )
        if result_path != requested_path:
            logger.fatal(
                "xh2modelzoo did not publish artifacts to the requested output "
                f"directory: requested={requested_path!r}, returned={result_path!r}"
            )
        if os.path.islink(requested_path) or not os.path.isdir(requested_path):
            logger.fatal(
                "xh2modelzoo did not publish a formal artifact directory at "
                f"{requested_path!r}"
            )

    @staticmethod
    def cleanup_model_build_temporary_entries(output_dir):
        """Remove xh2modelzoo transaction files beside a published output."""

        output_path = Path(output_dir).expanduser().resolve()
        exact_names = {f".{output_path.name}.xhbuild.lock"}
        prefixes = tuple(
            f".{output_path.name}.{purpose}-"
            for purpose in (
                "xhbuild",
                "recipe",
                "quant",
                "quant-skip",
                "cleanup",
            )
        )
        removed = []
        try:
            candidates = tuple(output_path.parent.iterdir())
        except OSError as exc:
            logger.warning(
                f"Cannot inspect model build temporary entries beside "
                f"{output_path}: {exc}"
            )
            return

        for candidate in candidates:
            if candidate.name not in exact_names and not candidate.name.startswith(
                prefixes
            ):
                continue
            try:
                if candidate.is_symlink() or not candidate.is_dir():
                    candidate.unlink()
                else:
                    shutil.rmtree(candidate)
            except OSError as exc:
                logger.warning(
                    f"Cannot remove model build temporary entry {candidate}: {exc}"
                )
            else:
                removed.append(candidate.name)
        if removed:
            logger.info(f"Removed xh2modelzoo temporary entries: {sorted(removed)}")

    @staticmethod
    def format_xh2modelzoo_error(exc):
        """Preserve structured error details returned by xh2modelzoo."""

        to_dict = getattr(exc, "to_dict", None)
        if callable(to_dict):
            try:
                payload = to_dict()
            except Exception:
                payload = None
            if isinstance(payload, dict):
                return json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
        return str(exc)

    @staticmethod
    def configure_autoround_pythonpath():
        """Expose the AutoRound source bundled beside the xh2modelzoo checkout."""

        spec = importlib.util.find_spec("xhmodel_merak")
        package_locations = (
            list(spec.submodule_search_locations or [])
            if spec is not None and spec.submodule_search_locations
            else []
        )
        if package_locations:
            xh2modelzoo_root = Path(package_locations[0]).resolve().parent
        elif spec is not None and spec.origin:
            xh2modelzoo_root = Path(spec.origin).resolve().parent.parent
        else:
            logger.fatal("Unable to locate the installed xh2modelzoo package")

        candidates = [
            xh2modelzoo_root / "third_party" / "auto-round",
            xh2modelzoo_root.parent / "gptqmodel" / "third_party" / "auto-round",
        ]
        gptqmodel_spec = importlib.util.find_spec("gptqmodel")
        gptqmodel_locations = (
            list(gptqmodel_spec.submodule_search_locations or [])
            if gptqmodel_spec is not None and gptqmodel_spec.submodule_search_locations
            else []
        )
        if gptqmodel_locations:
            candidates.append(
                Path(gptqmodel_locations[0]).resolve().parent
                / "third_party"
                / "auto-round"
            )

        autoround_root = next(
            (
                path
                for path in candidates
                if (path / "auto_round" / "__init__.py").is_file()
            ),
            None,
        )
        if autoround_root is None:
            logger.fatal(
                "Unable to locate AutoRound. Expected auto_round/__init__.py in: "
                f"{[str(path) for path in candidates]}"
            )

        autoround_path = str(autoround_root)
        current_pythonpath = [
            path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path
        ]
        if autoround_path not in current_pythonpath:
            os.environ["PYTHONPATH"] = os.pathsep.join(
                [autoround_path] + current_pythonpath
            )
        if autoround_path not in sys.path:
            sys.path.insert(0, autoround_path)
        logger.info(f"AutoRound Python path configured: {autoround_path}")
        return autoround_path

    def resolve_model_build_request(
        self,
        model_id,
        parameters,
        description,
        device,
    ):
        supported_fields = {
            "method",
            "profile",
            "low_memory",
            "precision",
            "deployment_precision",
            "speculative",
            "lora",
            "prefill_chunk_length",
            "context_length",
        }
        unsupported_fields = sorted(set(self.quant_cfg) - supported_fields)
        if unsupported_fields:
            logger.fatal(f"Unsupported quant fields: {unsupported_fields}")

        requested_method = self.quant_cfg.get("method", "auto")
        if requested_method is not None:
            if not isinstance(requested_method, str):
                logger.fatal("quant.method must be null or a string")
            requested_method = requested_method.strip().lower()
            if requested_method not in {"auto", "gptq", "autoround"}:
                logger.fatal(
                    "quant.method must be one of: auto, null, gptq, autoround; "
                    f"got {requested_method!r}"
                )

        supported_methods = description.get("quant_methods", [])
        if not isinstance(supported_methods, list):
            logger.fatal(f"Invalid quant_methods description for {model_id!r}")
        if (
            requested_method not in {None, "auto"}
            and requested_method not in supported_methods
        ):
            logger.fatal(
                f"Model {model_id!r} does not support quant method "
                f"{requested_method!r}. Supported methods: {supported_methods}"
            )
        if self.quantized_model_dir is not None and requested_method is None:
            logger.fatal(
                "quant.method=null cannot be combined with " "model.quantized_model_dir"
            )

        request = {
            "model_id": model_id,
            "model_dir": self.model_dir,
            "output_dir": self.quant_output_dir,
            "device": device,
        }
        resources = self.resolve_resources(parameters)
        if resources:
            request["resources"] = resources
        resolved_method = requested_method
        if requested_method == "auto":
            if self.quantized_model_dir is not None:
                resolved_method = self.resolve_checkpoint_quant_method(
                    self.quantized_model_dir,
                    supported_methods,
                )
                request["quant_method"] = resolved_method
        else:
            request["quant_method"] = requested_method

        if self.quantized_model_dir is not None:
            request["quant_checkpoint"] = self.quantized_model_dir

        profile = self.resolve_profile(parameters)
        if profile is not None:
            request["profile"] = profile

        low_memory = self.resolve_low_memory(parameters)
        if low_memory is not None:
            request["low_memory"] = low_memory

        precision = self.resolve_precision(description)
        if precision is not None:
            request["precision"] = precision

        deployment_precision = self.resolve_deployment_precision(parameters)
        if deployment_precision is not None:
            request["deployment_precision"] = deployment_precision

        speculative, sources = self.resolve_speculative(parameters, description)
        if speculative is not None:
            request["speculative"] = speculative
        if sources:
            request["sources"] = sources

        lora = self.resolve_lora(parameters)
        if lora is not None:
            request["lora"] = lora

        self.resolve_autoregressive_lengths(request, parameters)

        effective_weight = (
            precision["weight"]
            if precision is not None
            else description.get("default_precision", {}).get("weight")
        )
        if resolved_method is None:
            if precision is not None and effective_weight != "w16":
                logger.fatal("quant.method=null requires a W16 precision")
            if precision is None:
                default_activation = description.get("default_precision", {}).get(
                    "activation"
                )
                derived_precision = {
                    "weight": "w16",
                    "activation": default_activation,
                }
                if derived_precision not in description.get("supported_precisions", []):
                    logger.fatal(
                        f"Model {model_id!r} does not support export without "
                        f"weight quantization. Required precision: "
                        f"{derived_precision}"
                    )
        if resolved_method not in {None, "auto"} and effective_weight == "w16":
            logger.fatal(
                f"quant.method={resolved_method} cannot be combined with W16 precision"
            )

        will_quantize = (
            self.quantized_model_dir is None
            and resolved_method is not None
            and effective_weight != "w16"
            and bool(supported_methods)
        )
        if will_quantize:
            request["quant_output_dir"] = self.quantized_output_dir
            runtime_mode = "quantize_and_export"
        elif self.quantized_model_dir is not None:
            runtime_mode = "existing_quantized_model"
        else:
            runtime_mode = "export_only"
        return request, runtime_mode

    def resolve_profile(self, parameters):
        """Select a registered static export profile without model-specific rules."""
        if "profile" not in self.quant_cfg:
            return None
        value = self.quant_cfg["profile"]
        if not isinstance(value, str) or not value.strip():
            logger.fatal("quant.profile must be a non-empty string")
        specification = parameters.get("profile")
        if not isinstance(specification, dict):
            logger.fatal("The selected model does not accept quant.profile")
        choices = specification.get("choices")
        if not isinstance(choices, list) or not choices or any(
            not isinstance(choice, str) or not choice for choice in choices
        ):
            logger.fatal("Invalid profile choices from xh2modelzoo")
        value = value.strip()
        if value not in choices:
            logger.fatal(f"Unsupported quant.profile {value!r}; choices: {choices}")
        return value

    def resolve_resources(self, parameters):
        value = self.resources_cfg
        if value is None:
            value = {}
        if not isinstance(value, dict):
            logger.fatal("resources must be a mapping")

        description = parameters.get("resources")
        if description is None:
            if value:
                logger.fatal("The selected model does not accept resources")
            return None
        if not isinstance(description, dict):
            logger.fatal("Invalid resources description from xh2modelzoo")
        resource_names = description.get("keys")
        if not isinstance(resource_names, list) or any(
            not isinstance(name, str) or not name for name in resource_names
        ):
            logger.fatal("Invalid resource keys description from xh2modelzoo")

        unknown_resources = sorted(set(value) - set(resource_names))
        if unknown_resources:
            logger.fatal(
                f"Unsupported resources: {unknown_resources}. "
                f"Required resources: {sorted(resource_names)}"
            )
        missing_resources = sorted(set(resource_names) - set(value))
        if description.get("required") is True and missing_resources:
            logger.fatal(f"Missing required resources: {missing_resources}")

        resolved = {}
        self.resource_paths = []
        for name, path in value.items():
            if not isinstance(path, str) or not path.strip():
                logger.fatal(f"resources.{name} must be a non-empty path string")
            path = os.path.abspath(os.path.expanduser(path.strip()))
            if not os.path.exists(path):
                logger.fatal(f"Resource path does not exist: {path}")
            self.resource_paths.append(path)
            resolved[name] = path
        return resolved or None

    def resolve_low_memory(self, parameters):
        value = self.quant_cfg.get("low_memory", "auto")
        if isinstance(value, str):
            if value.strip().lower() == "auto":
                return None
            logger.fatal("quant.low_memory must be auto, true, or false")
        if not isinstance(value, bool):
            logger.fatal("quant.low_memory must be auto, true, or false")

        description = parameters.get("low_memory")
        if not isinstance(description, dict):
            logger.fatal(
                "quant.low_memory cannot be set for this model; "
                "use auto to follow its registered export mode"
            )
        variants = description.get("variants")
        if not isinstance(variants, dict):
            logger.fatal("Invalid low_memory description from xh2modelzoo")
        supported_values = {
            choice
            for variant in variants.values()
            if isinstance(variant, dict)
            for choice in variant.get("choices", [])
            if isinstance(choice, bool)
        }
        if value not in supported_values:
            logger.fatal(
                f"quant.low_memory={value} is not supported by this model; "
                f"supported values: {sorted(supported_values)}"
            )
        return value

    def resolve_deployment_precision(self, parameters):
        value = self.quant_cfg.get("deployment_precision", "auto")
        if value is None:
            return None
        if isinstance(value, str):
            if value.strip().lower() == "auto":
                return None
            logger.fatal("quant.deployment_precision must be auto, null, or a mapping")
        if not isinstance(value, dict) or not value:
            logger.fatal(
                "quant.deployment_precision must be auto, null, or a non-empty mapping"
            )

        description = parameters.get("deployment_precision")
        if not isinstance(description, dict):
            logger.fatal(
                "quant.deployment_precision cannot be set for this model; "
                "use auto to follow its registered deployment precision"
            )
        components = description.get("components")
        if not isinstance(components, dict):
            logger.fatal("Invalid deployment_precision description from xh2modelzoo")

        unknown_components = sorted(set(value) - set(components))
        if unknown_components:
            logger.fatal(
                "Unsupported deployment precision components: "
                f"{unknown_components}. Supported components: {sorted(components)}"
            )

        resolved = {}
        for component, quant_type in value.items():
            component_description = components[component]
            choices = (
                component_description.get("choices")
                if isinstance(component_description, dict)
                else None
            )
            if not isinstance(quant_type, str) or not isinstance(choices, list):
                logger.fatal(
                    f"Invalid deployment precision configuration for {component!r}"
                )
            quant_type = quant_type.strip()
            if quant_type not in choices:
                logger.fatal(
                    f"Unsupported deployment precision {quant_type!r} for "
                    f"component {component!r}. Supported values: {choices}"
                )
            resolved[component] = quant_type

        for component, quant_type in resolved.items():
            shared_with = components[component].get("shared_with", [])
            shared_values = {resolved[name] for name in shared_with if name in resolved}
            if len(shared_values) > 1:
                logger.fatal(
                    f"Deployment precision components {shared_with} share one "
                    "exporter QuantScheme and must use the same value"
                )
        return resolved

    def resolve_precision(self, description):
        precision = self.quant_cfg.get("precision")
        if precision is None:
            return None
        if not isinstance(precision, dict):
            logger.fatal("quant.precision must be a mapping")
        required_fields = {"weight", "activation"}
        if set(precision) != required_fields:
            logger.fatal("quant.precision must contain exactly weight and activation")
        resolved = {}
        for field in sorted(required_fields):
            value = precision[field]
            if not isinstance(value, str) or not value.strip():
                logger.fatal(f"quant.precision.{field} must be a non-empty string")
            resolved[field] = value.strip().lower()
        supported = description.get("supported_precisions", [])
        if resolved not in supported:
            logger.fatal(
                f"Unsupported quant.precision {resolved!r}. "
                f"Supported precisions: {supported}"
            )
        return resolved

    def resolve_speculative(self, parameters, description):
        value = self.quant_cfg.get("speculative")
        if value is None:
            return None, {}
        if not isinstance(value, dict):
            logger.fatal("quant.speculative must be null or a mapping")
        supported_fields = {"mode", "model_dir", "num_draft_tokens"}
        unknown_fields = sorted(set(value) - supported_fields)
        if unknown_fields:
            logger.fatal(f"Unsupported quant.speculative fields: {unknown_fields}")
        mode = value.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            logger.fatal("quant.speculative.mode must be a non-empty string")
        mode = mode.strip().lower()
        speculative_parameter = parameters.get("speculative")
        choices = (
            speculative_parameter.get("mode", {}).get("choices", [])
            if isinstance(speculative_parameter, dict)
            else []
        )
        if mode not in choices:
            logger.fatal(
                f"Model does not support speculative mode {mode!r}. "
                f"Supported modes: {choices}"
            )

        request = {"mode": mode}
        num_draft_tokens = value.get("num_draft_tokens")
        if num_draft_tokens is not None:
            if (
                isinstance(num_draft_tokens, bool)
                or not isinstance(num_draft_tokens, int)
                or num_draft_tokens <= 0
            ):
                logger.fatal(
                    "quant.speculative.num_draft_tokens must be a positive integer"
                )
            request["num_draft_tokens"] = num_draft_tokens

        variants = description.get("workflow_variants", [])
        variant = next(
            (
                item
                for item in variants
                if isinstance(item, dict) and item.get("name") == mode
            ),
            None,
        )
        required_sources = variant.get("required_sources", []) if variant else []
        model_dir = value.get("model_dir")
        if len(required_sources) > 1:
            logger.fatal(
                f"Speculative mode {mode!r} requires multiple model sources, "
                "which HMATC does not support yet"
            )
        if required_sources:
            if model_dir is None:
                logger.fatal(
                    f"quant.speculative.model_dir is required for mode {mode!r}"
                )
            model_dir = self.normalize_model_directory(
                model_dir,
                "quant.speculative.model_dir",
            )
            return request, {required_sources[0]: model_dir}
        if model_dir is not None:
            logger.fatal(f"quant.speculative.model_dir is not used by mode {mode!r}")
        return request, {}

    def resolve_lora(self, parameters):
        value = self.quant_cfg.get("lora")
        if value is None:
            return None
        if "lora" not in parameters:
            logger.fatal("The selected model does not support quant.lora")
        if not isinstance(value, dict):
            logger.fatal("quant.lora must be null or a mapping")
        if set(value) != {"adapter_dirs"}:
            logger.fatal("quant.lora must contain exactly adapter_dirs")
        adapter_dirs = value["adapter_dirs"]
        if not isinstance(adapter_dirs, list) or not adapter_dirs:
            logger.fatal("quant.lora.adapter_dirs must be a non-empty list")
        paths = [
            self.normalize_model_directory(path, "quant.lora.adapter_dirs")
            for path in adapter_dirs
        ]
        return {"paths": paths}

    def resolve_autoregressive_lengths(self, request, parameters):
        resolved = {}
        for field in ("context_length", "prefill_chunk_length"):
            value = self.quant_cfg.get(field)
            if value is None:
                continue
            if field not in parameters:
                logger.fatal(f"quant.{field} does not apply to the selected model")
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                logger.fatal(f"quant.{field} must be a positive integer")
            request[field] = value
            resolved[field] = value

        if "context_length" not in parameters:
            return
        context = resolved.get(
            "context_length",
            parameters["context_length"].get("default"),
        )
        prefill = resolved.get(
            "prefill_chunk_length",
            parameters["prefill_chunk_length"].get("default"),
        )
        maximum = parameters["context_length"].get("maximum")
        if maximum is not None and context > maximum:
            logger.fatal(
                f"quant.context_length must not exceed {maximum}; got {context}"
            )
        if prefill > context:
            logger.fatal(
                "quant.prefill_chunk_length must not exceed quant.context_length"
            )

    @staticmethod
    def validate_disjoint_output_paths(first, second):
        first_path = os.path.realpath(os.path.abspath(os.path.expanduser(first)))
        second_path = os.path.realpath(os.path.abspath(os.path.expanduser(second)))
        try:
            common_path = os.path.commonpath((first_path, second_path))
        except ValueError:
            return
        if common_path in {first_path, second_path}:
            logger.fatal(
                f"Model build output directories must not overlap: "
                f"{first_path}, {second_path}"
            )

    @staticmethod
    def resolve_checkpoint_quant_method(path, supported_methods):
        if not supported_methods:
            logger.fatal("The selected model does not accept quantized checkpoints")

        metadata_names = (
            "quantization_config.json",
            "quantize_config.json",
            "quant_config.json",
            "config.json",
        )
        evidence = set()

        def collect(item):
            if isinstance(item, dict):
                for key, child in item.items():
                    if key in {
                        "provider",
                        "quant_method",
                        "method",
                        "algorithm",
                        "backend",
                        "packing_format",
                        "recipe",
                    } and isinstance(child, str):
                        evidence.add(child.strip().lower().replace("_", "-"))
                    collect(child)
            elif isinstance(item, list):
                for child in item:
                    collect(child)

        metadata_paths = [os.path.join(path, name) for name in metadata_names]
        metadata_paths.extend(
            sorted(glob.glob(os.path.join(path, "*_provenance.json")))
        )
        for metadata_path in dict.fromkeys(metadata_paths):
            if not os.path.isfile(metadata_path):
                continue
            if "autoround" in os.path.basename(metadata_path):
                evidence.add("autoround")
            try:
                with open(metadata_path, encoding="utf-8") as file:
                    collect(json.load(file))
            except (OSError, json.JSONDecodeError) as exc:
                logger.fatal(
                    f"Cannot parse quantized model metadata {metadata_path}: {exc}"
                )

        detected = None
        if any("autoround" in item or "auto-round" in item for item in evidence):
            detected = "autoround"
        elif any(item == "qat" or "qat" in item for item in evidence):
            detected = "qat"
        elif any("gptq" in item for item in evidence):
            detected = "gptq"
        elif len(supported_methods) == 1:
            detected = supported_methods[0]

        if detected is None:
            logger.fatal(
                "Cannot determine the quantization method from "
                f"model.quantized_model_dir={path!r}; configure quant.method "
                "explicitly"
            )
        if detected not in supported_methods:
            logger.fatal(
                f"Quantized model method {detected!r} is not supported by the "
                f"selected model. Supported methods: {supported_methods}"
            )
        return detected

    def prepare_model_build_output(self, path):
        output_path = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
        protected_paths = [
            self.model_dir,
            self.quantized_model_dir,
            *self.resource_paths,
        ]
        for protected_path in protected_paths:
            if protected_path is None:
                continue
            protected_path = os.path.realpath(protected_path)
            try:
                common_path = os.path.commonpath((output_path, protected_path))
            except ValueError:
                continue
            if common_path in {output_path, protected_path}:
                logger.fatal(
                    f"Model build output {output_path} must not overlap input "
                    f"directory {protected_path}"
                )

        save_path = os.path.realpath(self.save_dir)
        try:
            save_common_path = os.path.commonpath((output_path, save_path))
        except ValueError:
            save_common_path = None
        if save_common_path == output_path:
            logger.fatal(
                f"Model build output must not be the save directory or one "
                f"of its parents: {output_path}"
            )

        if os.path.lexists(output_path):
            if os.path.islink(output_path) or not os.path.isdir(output_path):
                logger.fatal(f"Model build output must be a directory: {output_path}")
            logger.warning(f"Overwriting existing model build output: {output_path}")
            shutil.rmtree(output_path)

    def validate_quant_output_dir(self):
        output_dir = os.path.abspath(os.path.expanduser(self.quant_output_dir))
        model_dir = os.path.abspath(self.model_dir)
        save_dir = os.path.abspath(self.save_dir)
        try:
            model_common_path = os.path.commonpath((output_dir, model_dir))
            save_common_path = os.path.commonpath((output_dir, save_dir))
        except ValueError:
            model_common_path = None
            save_common_path = None

        if model_common_path == output_dir:
            logger.fatal(
                "HMATC_QUANT_OUTPUT_DIR must not be the quantization input "
                f"directory or one of its parents: {output_dir}"
            )
        if save_common_path == output_dir:
            logger.fatal(
                "HMATC_QUANT_OUTPUT_DIR must not be the save directory or one "
                f"of its parents: {output_dir}"
            )
        self.quant_output_dir = output_dir

    def discover_build_components(self):
        self.validate_build_config()
        # Discovery may fall back to the legacy layout before structured LoRA
        # metadata is available. Reset the state for every discovery pass so
        # all build paths can consume it safely.
        self.lora_build_components = set()
        self.lora_component_roles = {}
        hmquant_dir = os.path.realpath(self.build_input_dir)
        if not os.path.isdir(hmquant_dir):
            logger.fatal(
                f"HMQuant directory does not exist: {hmquant_dir}; "
                "run quant/export first or check save_dir and target"
            )

        export_info_path = os.path.join(hmquant_dir, "export_meta_info.json")
        if not os.path.lexists(export_info_path):
            logger.warning(
                f"Structured artifact description not found: {export_info_path}; "
                "falling back to legacy ONNX discovery"
            )
            return self.discover_legacy_build_components(hmquant_dir)
        try:
            with open(export_info_path, encoding="utf-8") as file:
                export_info = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            logger.fatal(f"Cannot parse {export_info_path}: {exc}")
        if not isinstance(export_info, dict) or not export_info:
            logger.fatal(
                f"Invalid export_meta_info.json under {hmquant_dir}: "
                "expected a non-empty mapping"
            )

        components = {}
        lora_components = set()
        lora_component_roles = {}
        build_types = {"prefill", "decode", "hmonnx"}
        supported_types = build_types | {"onnx", "tokenizer", "embedding", "json"}
        # LoRA adapters are nested as lora -> <adapter> -> components. Only the
        # adapter's own prefill and decode graphs differ from the base package;
        # visual, draft, embedding and tokenizer entries repeat the base ones.
        lora_info = export_info.get("lora")
        if isinstance(lora_info, dict):
            for adapter_name, adapter_entries in lora_info.items():
                if not isinstance(adapter_name, str) or not adapter_name.strip():
                    logger.fatal("Invalid LoRA adapter name in export_meta_info.json")
                if not isinstance(adapter_entries, dict):
                    logger.fatal(
                        f"Invalid LoRA adapter entry {adapter_name!r}: expected a mapping"
                    )
                for graph_name in ("prefill", "decode"):
                    entry = adapter_entries.get(graph_name)
                    if entry is None:
                        logger.fatal(
                            f"LoRA adapter {adapter_name!r} has no {graph_name!r} graph"
                        )
                    component_name = f"{adapter_name}_{graph_name}"
                    if component_name in components:
                        logger.fatal(
                            f"Duplicate build component {component_name!r} from LoRA "
                            f"adapter {adapter_name!r}"
                        )
                    components[component_name] = self.resolve_export_entry(
                        component_name, entry, hmquant_dir, supported_types, build_types
                    )
                    lora_components.add(component_name)
                    lora_component_roles[component_name] = graph_name
        for component_name, entry in export_info.items():
            if component_name == "lora":
                continue
            if not isinstance(component_name, str) or not component_name:
                logger.fatal("Invalid component name in export_meta_info.json")
            if not isinstance(entry, dict) or set(entry) != {"path", "type"}:
                logger.fatal(
                    f"Invalid export entry {component_name!r}: expected exactly "
                    "path and type"
                )
            components[component_name] = self.resolve_export_entry(
                component_name, entry, hmquant_dir, supported_types, build_types
            )

        components = {
            name: component
            for name, component in components.items()
            if component is not None
        }
        lora_components &= set(components)
        lora_component_roles = {
            name: role
            for name, role in lora_component_roles.items()
            if name in components
        }

        if not components:
            logger.fatal(
                f"No compileable prefill, decode, or hmonnx components are "
                f"declared in {export_info_path}"
            )

        unknown_components = sorted(set(self.build_components_cfg) - set(components))
        if unknown_components:
            logger.fatal(
                f"Unknown build components: {unknown_components}. "
                f"Available components: {sorted(components)}"
            )
        self.lora_build_components = lora_components
        self.lora_component_roles = lora_component_roles
        return components

    def get_component_build_config(self, component_name):
        """Return role defaults followed by component-specific overrides."""
        config = {}
        role = self.lora_component_roles.get(component_name)
        if role is not None:
            config.update(self.build_components_cfg.get(role, {}))
        overrides = self.build_components_cfg.get(component_name, {})
        extras = {**config.get("build_kwargs", {}), **overrides.get("build_kwargs", {})}
        config.update(overrides)
        if extras:
            config["build_kwargs"] = extras
        return config

    @staticmethod
    def validate_extra_build_kwargs(value, location):
        """Allow compiler-specific JSON options, keeping routing owned by HMATC."""
        if not isinstance(value, dict) or any(
            not isinstance(key, str) or not key.strip() for key in value
        ):
            logger.fatal(f"{location} must be a mapping with non-empty string keys")
        reserved = {"hmonnx", "hmm_name", "output", "target", "output_name", "output_dir"}
        conflicts = sorted(set(value) & reserved)
        if conflicts:
            logger.fatal(f"{location} cannot override HMATC routing/naming fields: {conflicts}")
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            logger.fatal(f"{location} must contain finite JSON-compatible values: {exc}")

    @staticmethod
    def resolve_export_entry(
        component_name, entry, hmquant_dir, supported_types, build_types
    ):
        """Validate one export entry and return its compile info, or None."""
        if not isinstance(entry, dict) or set(entry) != {"path", "type"}:
            logger.fatal(
                f"Invalid export entry {component_name!r}: expected exactly path and type"
            )
        relative_path = entry["path"]
        component_type = entry["type"]
        if component_type not in supported_types:
            logger.fatal(
                f"Invalid export type for {component_name!r}: {component_type!r}"
            )
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or "\\" in relative_path
            or os.path.isabs(relative_path)
            or PureWindowsPath(relative_path).drive
            or any(part in {"", ".", ".."} for part in relative_path.split("/"))
        ):
            logger.fatal(
                f"Invalid package-relative path for export entry "
                f"{component_name!r}: {relative_path!r}"
            )
        # Runtime resources (including alternative embedding formats) are not
        # build inputs. Validate their metadata, but leave file checks to the
        # stage that consumes them.
        if component_type not in build_types:
            return None
        artifact_path = os.path.join(hmquant_dir, *relative_path.split("/"))
        resolved_artifact_path = os.path.realpath(artifact_path)
        try:
            confined = (
                os.path.commonpath((hmquant_dir, resolved_artifact_path)) == hmquant_dir
            )
        except ValueError:
            confined = False
        if not confined:
            logger.fatal(
                f"Export entry {component_name!r} resolves outside the "
                f"artifact directory: {relative_path!r}"
            )
        if os.path.islink(artifact_path) or not os.path.isfile(artifact_path):
            logger.fatal(
                f"Export entry {component_name!r} does not reference an "
                f"existing regular file: {artifact_path}"
            )
        return {"path": resolved_artifact_path, "type": component_type}

    def discover_legacy_build_components(self, hmquant_dir):
        components = {}
        non_build_directories = {"environments", "runtime"}
        # Legacy exports place each compileable ONNX in a direct child
        # directory. Keep discovery deliberately shallow so unrelated nested
        # ONNX resources are not silently treated as build components. Newer
        # exports may also carry environment snapshots for reproducibility;
        # those are metadata, never compileable components.
        for component_name in sorted(os.listdir(hmquant_dir)):
            if component_name in non_build_directories:
                continue
            component_dir = os.path.join(hmquant_dir, component_name)
            if not os.path.isdir(component_dir):
                continue
            hmonnx = self.find_component_hmonnx(component_dir)
            if hmonnx is not None:
                resolved_hmonnx = os.path.realpath(hmonnx)
                try:
                    confined = (
                        os.path.commonpath((hmquant_dir, resolved_hmonnx))
                        == hmquant_dir
                    )
                except ValueError:
                    confined = False
                if (
                    not confined
                    or os.path.islink(component_dir)
                    or os.path.islink(hmonnx)
                ):
                    logger.fatal(
                        f"Legacy HMONNX component {component_name!r} resolves "
                        f"outside the artifact directory or through a symlink: "
                        f"{hmonnx}"
                    )
                components[component_name] = {
                    "path": resolved_hmonnx,
                    "type": None,
                }

        if not components:
            logger.fatal(f"No HMONNX components found under {hmquant_dir}")

        unknown_components = sorted(set(self.build_components_cfg) - set(components))
        if unknown_components:
            logger.fatal(
                f"Unknown build components: {unknown_components}. "
                f"Available components: {sorted(components)}"
            )
        return components

    @staticmethod
    def find_component_hmonnx(component_dir):
        patterns = ("*_with_act.onnx", "hmquant_*.onnx", "*.onnx")
        for pattern in patterns:
            matches = sorted(
                path
                for path in glob.glob(os.path.join(component_dir, pattern))
                if os.path.isfile(path)
            )
            if len(matches) > 1:
                logger.fatal(
                    f"Multiple HMONNX files match {pattern!r} under "
                    f"{component_dir}: {matches}"
                )
            if matches:
                return os.path.abspath(matches[0])
        return None

    def resolve_component_build_config(
        self,
        component_name,
        artifact_type,
        inferred_type=None,
    ):
        top_level_fields = set(self.build_cfg) - {"components"}
        unknown_top_level = sorted(top_level_fields - set(BUILD_DEFAULTS))
        if unknown_top_level:
            logger.fatal(
                f"Unsupported build fields: {unknown_top_level}. "
                f"Supported fields: {sorted(BUILD_DEFAULTS)}"
            )

        component_cfg = self.get_component_build_config(component_name)
        unknown_component_fields = sorted(set(component_cfg) - BUILD_COMPONENT_FIELDS)
        if unknown_component_fields:
            logger.fatal(
                f"Unsupported fields in build.components.{component_name}: "
                f"{unknown_component_fields}. Supported fields: "
                f"{sorted(BUILD_COMPONENT_FIELDS)}"
            )

        resolved = copy.deepcopy(BUILD_DEFAULTS)
        resolved["enable_build"] = component_cfg.get("enable_build", True)
        for field in BUILD_DEFAULTS:
            if field == "build_kwargs":
                continue
            if field in self.build_cfg:
                resolved[field] = self.build_cfg[field]
            if field in component_cfg:
                resolved[field] = component_cfg[field]
        extras = copy.deepcopy(
            {
                **self.build_cfg.get("build_kwargs", {}),
                **component_cfg.get("build_kwargs", {}),
            }
        )
        self.validate_extra_build_kwargs(
            extras, f"build.components.{component_name}.build_kwargs"
        )
        sharding = extras.get("device_sharding_config")
        if isinstance(sharding, str):
            sharding = os.path.abspath(os.path.expanduser(sharding))
            if not os.path.isfile(sharding):
                logger.fatal(f"device_sharding_config does not exist: {sharding}")
            extras["device_sharding_config"] = sharding
        resolved["build_kwargs"] = extras
        if resolved["parallel_jobs"] is None:
            resolved["parallel_jobs"] = default_build_parallel_jobs()
        explicit_type = component_cfg.get("type")
        if artifact_type is None:
            if explicit_type is None:
                if inferred_type is None:
                    logger.fatal(
                        f"Cannot infer build type for component {component_name!r}: "
                        "the HMONNX contains KV Cache nodes, but its LLM feature "
                        "sequence length cannot be determined. Configure "
                        f"build.components.{component_name}.type as prefill or decode"
                    )
                resolved["type"] = inferred_type
            else:
                resolved["type"] = explicit_type
                normalized_type = (
                    explicit_type.strip().lower()
                    if isinstance(explicit_type, str)
                    else explicit_type
                )
                if inferred_type is not None and normalized_type != inferred_type:
                    logger.fatal(
                        f"build component {component_name!r} type is configured "
                        f"as {explicit_type!r}, but its HMONNX graph was detected "
                        f"as {inferred_type!r}"
                    )
                if inferred_type is None:
                    if normalized_type == "hmonnx":
                        logger.fatal(
                            f"Cannot infer whether build component "
                            f"{component_name!r} is prefill or decode from its "
                            "HMONNX graph; configure "
                            f"build.components.{component_name}.type as prefill "
                            "or decode"
                        )
                    logger.warning(
                        f"Cannot verify the configured type for component "
                        f"{component_name!r} from its HMONNX graph; using "
                        f"type={explicit_type!r}"
                    )
        elif explicit_type is None:
            resolved["type"] = artifact_type
        else:
            resolved["type"] = explicit_type
            normalized_type = (
                explicit_type.strip().lower()
                if isinstance(explicit_type, str)
                else explicit_type
            )
            if normalized_type != artifact_type:
                logger.fatal(
                    f"build component {component_name!r} type is configured "
                    f"as {explicit_type!r}, but export_meta_info.json declares "
                    f"{artifact_type!r}"
                )
        self.validate_component_build_config(component_name, resolved)
        return resolved

    @staticmethod
    def validate_component_build_config(component_name, config):
        if not isinstance(config["enable_build"], bool):
            logger.fatal(
                f"build component {component_name!r} field enable_build "
                "must be a boolean"
            )
        for field in BUILD_BOOLEAN_FIELDS:
            if not isinstance(config[field], bool):
                logger.fatal(
                    f"build component {component_name!r} field {field} "
                    "must be a boolean"
                )
        component_type = config["type"]
        if not isinstance(component_type, str):
            logger.fatal(f"build component {component_name!r} type must be a string")
        component_type = component_type.strip().lower()
        if component_type not in BUILD_COMPONENT_TYPES:
            logger.fatal(
                f"build component {component_name!r} type must be one of: "
                f"{sorted(BUILD_COMPONENT_TYPES)}"
            )
        config["type"] = component_type

        flash_attention = config["flash_attention"]
        if type(flash_attention) is not int or flash_attention not in (0, 1, 2):
            logger.fatal(
                f"build component {component_name!r} flash_attention "
                "must be one of: 0, 1, 2"
            )
        for field in BUILD_POSITIVE_INTEGER_FIELDS:
            value = config[field]
            if type(value) is not int or value <= 0:
                logger.fatal(
                    f"build component {component_name!r} field {field} "
                    "must be a positive integer"
                )
        prefill_chunk_length = config["prefill_chunk_length"]
        if prefill_chunk_length is not None and (
            type(prefill_chunk_length) is not int or prefill_chunk_length <= 0
        ):
            logger.fatal(
                f"build component {component_name!r} field "
                "prefill_chunk_length must be null or a positive integer"
            )
        context_length = config["context_length"]
        if config["type"] in {"prefill", "decode"} and context_length is not None:
            if type(context_length) is not int or context_length <= 0:
                logger.fatal(
                    f"build component {component_name!r} field context_length "
                    "must be null or a positive integer"
                )
        parallel_jobs = config["parallel_jobs"]
        if parallel_jobs is not None and (
            type(parallel_jobs) is not int or parallel_jobs <= 0
        ):
            logger.fatal(
                f"build component {component_name!r} field parallel_jobs "
                "must be null or a positive integer"
            )
        if config["ndevice"] not in (1, 2, 4):
            logger.fatal(
                f"build component {component_name!r} ndevice must be " "one of: 1, 2, 4"
            )
        if config["type"] == "decode" and config["batch"] != 1:
            logger.fatal(
                f"build component {component_name!r} is decode, so batch "
                "must equal 1"
            )

    @staticmethod
    def inspect_hmonnx(hmonnx):
        try:
            import onnx
        except ImportError as exc:
            logger.fatal(f"Failed to import onnx for inspecting HMONNX {hmonnx}: {exc}")

        try:
            model = onnx.load(hmonnx, load_external_data=False)
        except Exception as exc:
            logger.fatal(f"Failed to inspect HMONNX {hmonnx}: {exc}")

        has_kv_cache = False
        has_sliding_window_attention = False
        for node in model.graph.node:
            if node.op_type not in ("KVcache", "KVCacheProcess"):
                continue
            has_kv_cache = True
            for attr in node.attribute:
                if attr.name != "attention_max_length":
                    continue
                try:
                    attention_max_length = int(onnx.helper.get_attribute_value(attr))
                except (TypeError, ValueError) as exc:
                    logger.fatal(
                        f"Invalid attention_max_length in HMONNX {hmonnx} "
                        f"node {node.name!r}: {exc}"
                    )
                if attention_max_length > 0:
                    has_sliding_window_attention = True

        # A graph without KV Cache is an ordinary HMONNX component. LLM graphs
        # are classified from their rank-3 embedding input: sequence length one
        # is decode, while a larger static length is prefill. Ambiguous graphs
        # remain unclassified so callers must provide an explicit type.
        if not has_kv_cache:
            return {
                "type": "hmonnx",
                "has_sliding_window_attention": False,
            }

        rank_three_inputs = []
        for graph_input in model.graph.input:
            tensor_type = graph_input.type.tensor_type
            if not tensor_type.HasField("shape") or len(tensor_type.shape.dim) != 3:
                continue
            rank_three_inputs.append(graph_input)

        # xh2modelzoo exports the LLM embedding input as ``input_1`` for
        # compatibility, while some graphs retain the original
        # ``inputs_embeds`` name.  Other rank-3 inputs may be recurrent or
        # convolution cache state and must not make the feature input
        # ambiguous.  Keep the unique-rank-3 fallback for older exporters that
        # use a different feature input name.
        named_feature_inputs = [
            graph_input
            for graph_input in rank_three_inputs
            if graph_input.name in {"input_1", "inputs_embeds"}
        ]
        feature_input = None
        if len(named_feature_inputs) == 1:
            feature_input = named_feature_inputs[0]
        elif not named_feature_inputs and len(rank_three_inputs) == 1:
            feature_input = rank_three_inputs[0]

        inferred_type = None
        if feature_input is not None:
            sequence_dim = feature_input.type.tensor_type.shape.dim[1]
            if sequence_dim.HasField("dim_value") and sequence_dim.dim_value > 0:
                inferred_type = "decode" if sequence_dim.dim_value == 1 else "prefill"

        return {
            "type": inferred_type,
            "has_sliding_window_attention": has_sliding_window_attention,
        }

    @staticmethod
    def get_component_build_kwargs(config, prefill_length=None):
        build_kwargs = {
            "ncore": config["ncore"],
            "ndevice": config["ndevice"],
            "enable_common_subgraph": config["enable_common_subgraph"],
            "device_kernel_split": config["device_kernel_split"],
        }
        if config["type"] == "prefill":
            build_kwargs.update(
                {
                    "batch": config["batch"],
                    "flash_attn": config["flash_attention"],
                    "llm_opt": config["llm_opt"],
                    "all_logits": config["all_logits"],
                    "prefill_length": prefill_length,
                    "context_length": config["context_length"],
                    "is_prefill": True,
                }
            )
        elif config["type"] == "decode":
            build_kwargs.update(
                {
                    "batch": 1,
                    "llm_batch": config["batch"],
                    "flash_attn": config["flash_attention"],
                    "llm_opt": config["llm_opt"],
                    "all_logits": config["all_logits"],
                    "context_length": config["context_length"],
                    "is_prefill": False,
                }
            )
        else:
            build_kwargs.update(
                {
                    "batch": config["batch"],
                    "flash_attn": config["flash_attention"],
                }
            )
        build_kwargs["parallel_jobs"] = config["parallel_jobs"]
        extras = config.get("build_kwargs", {})
        XH2LmRunner.validate_extra_build_kwargs(extras, "build_kwargs")
        conflicts = sorted(set(extras) & set(build_kwargs))
        if conflicts:
            logger.fatal(
                f"build_kwargs duplicates structured build options: {conflicts}; "
                "configure these options directly in build/components"
            )
        build_kwargs.update(copy.deepcopy(extras))
        return build_kwargs

    @staticmethod
    def get_effective_component_config(
        config,
        hmonnx,
        hmm_path,
        prefill_length=None,
    ):
        effective = {
            "enable_build": config["enable_build"],
            "hmonnx": hmonnx,
            "hmm": hmm_path,
            "type": config["type"],
            "flash_attention": config["flash_attention"],
            "enable_common_subgraph": config["enable_common_subgraph"],
            "ncore": config["ncore"],
            "ndevice": config["ndevice"],
            "batch": config["batch"],
            "device_kernel_split": config["device_kernel_split"],
            "parallel_jobs": config["parallel_jobs"],
            "build_kwargs": copy.deepcopy(config.get("build_kwargs", {})),
        }
        if config["type"] in ("prefill", "decode"):
            effective.update(
                {
                    "llm_opt": config["llm_opt"],
                    "all_logits": config["all_logits"],
                    "context_length": config["context_length"],
                }
            )
        if config["type"] == "prefill":
            effective["prefill_chunk_length"] = prefill_length
        return effective

    def build(self):
        self.validate_build_config()
        try:
            from .exec.xh2_exec import Xh2Exec
        except ImportError as exc:
            logger.fatal(
                f"Failed to import XH2 build support; please install tcim: {exc}"
            )

        os.makedirs(self.build_output_dir, exist_ok=True)
        hmquant_dir = self.build_input_dir
        logger.info(
            f"Build stage started: model_id={self.model_id!r}, "
            f"artifact_prefix={self.artifact_prefix!r}, target={self.target!r}, "
            f"input={hmquant_dir!r}, output={self.build_output_dir!r}"
        )
        components = self.discover_build_components()
        logger.info(
            f"Build components discovered: count={len(components)}, "
            f"components={components!r}"
        )
        resolved_components = {}
        build_calls = {}
        skipped_components = []
        for component_name, component in components.items():
            hmonnx = component["path"]
            declared_type = component["type"]
            component_cfg = self.get_component_build_config(component_name)
            enable_build = component_cfg.get("enable_build", True)
            if not isinstance(enable_build, bool):
                logger.fatal(
                    f"build component {component_name!r} field enable_build "
                    "must be a boolean"
                )
            if not enable_build:
                unknown_component_fields = sorted(
                    set(component_cfg) - BUILD_COMPONENT_FIELDS
                )
                if unknown_component_fields:
                    logger.fatal(
                        f"Unsupported fields in build.components.{component_name}: "
                        f"{unknown_component_fields}. Supported fields: "
                        f"{sorted(BUILD_COMPONENT_FIELDS)}"
                    )
                resolved_components[component_name] = {
                    "enable_build": False,
                    "hmonnx": hmonnx,
                    "hmm": None,
                }
                skipped_components.append(component_name)
                logger.info(
                    f"Build component skipped: name={component_name!r}, "
                    "reason='enable_build is false'"
                )
                continue

            inspection = self.inspect_hmonnx(hmonnx)
            config = self.resolve_component_build_config(
                component_name,
                declared_type,
                inspection["type"],
            )
            prefill_length = None
            if config["type"] == "prefill":
                # Keeping this value as None prevents the compiler from applying
                # fill-length modification, which is unsupported together with
                # sliding-window attention.
                if inspection["has_sliding_window_attention"]:
                    logger.warning(
                        f"Sliding-window attention was detected for component "
                        f"{component_name!r}; configured prefill_chunk_length="
                        f"{config['prefill_chunk_length']} will not be passed to "
                        "the compiler"
                    )
                else:
                    prefill_length = config["prefill_chunk_length"]
            hmm_name = f"{self.artifact_prefix}_{component_name}"
            hmm_path = os.path.join(
                self.build_output_dir,
                f"{hmm_name}{'.hmms' if config['ndevice'] > 1 else '.hmm'}",
            )
            resolved_components[component_name] = self.get_effective_component_config(
                config,
                hmonnx,
                hmm_path,
                prefill_length,
            )
            build_calls[component_name] = {
                "hmonnx": hmonnx,
                "hmm_name": hmm_name,
                "output": self.build_output_dir,
                "target": self.target,
                **self.get_component_build_kwargs(config, prefill_length),
            }
            # LoRA graphs keep their weights as replaceable inputs so adapters
            # can be hot-swapped without recompiling.
            if component_name in self.lora_build_components:
                build_calls[component_name]["enable_bundle_lora_param"] = True
            logger.info(
                f"Build component resolved: name={component_name!r}, "
                f"type={config['type']!r}, source={hmonnx!r}, "
                f"artifact={hmm_path!r}"
            )
        effective_build_path = os.path.join(
            self.build_output_dir,
            "effective_build.yaml",
        )
        try:
            # Record the fully resolved build plan before compilation, including
            # Record manifest-declared and skipped components, inherited and
            # local settings, compiler-facing prefill lengths, and artifact paths.
            with open(effective_build_path, "w", encoding="utf-8") as file:
                yaml.safe_dump(
                    {"build": {"components": resolved_components}},
                    file,
                    sort_keys=False,
                )
        except OSError as exc:
            logger.fatal(
                f"Failed to save effective build configuration "
                f"{effective_build_path}: {exc}"
            )
        logger.info(f"Effective build configuration saved: {effective_build_path!r}")
        results = {}
        for component_name, build_kwargs in build_calls.items():
            logger.info(
                f"Build component started: name={component_name!r}, "
                f"source={build_kwargs['hmonnx']!r}"
            )
            hmm_path = Xh2Exec.build_from_hmonnx(**build_kwargs)
            if hmm_path is None:
                logger.fatal(
                    f"Failed to build component {component_name!r} from "
                    f"{build_kwargs['hmonnx']}"
                )
            results[component_name] = hmm_path
            logger.info(
                f"Build component completed: name={component_name!r}, "
                f"artifact={hmm_path!r}"
            )
        logger.info(
            f"Build stage completed: artifacts={results!r}, "
            f"skipped={skipped_components!r}"
        )
        return results


def lm_main(args, cfg):
    command = args.command
    runner = XH2LmRunner(cfg)
    logger.info(
        f"Large-model task selected: command={command!r}, "
        f"target={runner.target!r}, model_id={runner.model_id!r}, "
        f"output={runner.save_dir!r}"
    )
    if command == "quant":
        runner.quant()
    elif command == "build":
        runner.build()
    else:
        logger.fatal(f"Unknown command: {command!r}")
