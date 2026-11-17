# Copyright 2025 HOUMO AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""CLI presentation for the xh2modelzoo-backed large-model catalog."""

import json

import yaml

from .utils import logger

_HMATC_HANDLED_PARAMETERS = {
    "model_dir",
    "output_dir",
    "device",
    "low_memory",
    "profile",
    "precision",
    "deployment_precision",
    "quant_method",
    "quant_checkpoint",
    "quant_output_dir",
    "context_length",
    "prefill_chunk_length",
    "sources",
    "resources",
    "speculative",
    "lora",
}


def _load_catalog_api():
    try:
        from xhmodel_merak.model_build import describe_model, list_models
    except ImportError as exc:
        logger.fatal(f"Failed to import xh2modelzoo unified build API: {exc}")
    return list_models, describe_model


def _unsupported_required_parameters(parameters):
    return sorted(
        name
        for name, specification in parameters.items()
        if name not in _HMATC_HANDLED_PARAMETERS
        and isinstance(specification, dict)
        and specification.get("required") is True
    )


def get_supported_models(list_models, describe_model):
    """Return catalog summaries whose required inputs HMATC can provide."""

    supported = []
    for summary in list_models():
        model_id = summary.get("model_id") if isinstance(summary, dict) else None
        if not isinstance(model_id, str):
            continue
        parameters = describe_model(model_id)
        if not _unsupported_required_parameters(parameters):
            supported.append(summary)
    return supported


def build_hmatc_description(summary, parameters):
    """Translate xh2modelzoo parameters to HMATC's public YAML surface."""

    model = {"model_dir": parameters["model_dir"]}
    if "quant_checkpoint" in parameters:
        model["quantized_model_dir"] = {
            "default": None,
            "description": "Existing quantized model directory; omit to quantize model_dir.",
        }

    quant = {}
    quant_method = parameters.get("quant_method")
    if isinstance(quant_method, dict):
        methods = [
            value for value in quant_method.get("choices", []) if value is not None
        ]
        quant["method"] = {
            "default": "auto",
            "choices": ["auto"] + methods + [None],
            "description": (
                "auto selects the model workflow; null exports without new weight "
                "quantization."
            ),
        }

    for name in (
        "profile",
        "low_memory",
        "precision",
        "deployment_precision",
        "context_length",
        "prefill_chunk_length",
    ):
        if name in parameters:
            quant[name] = parameters[name]

    speculative = parameters.get("speculative")
    if isinstance(speculative, dict):
        translated = dict(speculative)
        translated["model_dir"] = {
            "default": None,
            "description": "Additional model directory when required by the selected mode.",
        }
        quant["speculative"] = translated

    lora = parameters.get("lora")
    if isinstance(lora, dict):
        quant["lora"] = {
            "default": None,
            "adapter_dirs": lora.get("paths", {"required": True}),
            "description": lora.get("description"),
        }

    result = {
        key: summary[key]
        for key in (
            "model_id",
            "display_name",
            "family",
            "task",
            "modalities",
            "variants",
        )
        if key in summary
    }
    result["model"] = model
    if "resources" in parameters:
        result["resources"] = parameters["resources"]
    if quant:
        result["quant"] = quant
    return result


def _format_precision(summary):
    precision = summary.get("default_precision") or {}
    weight = precision.get("weight", "-")
    activation = precision.get("activation", "-")
    return f"{weight}/{activation}"


def _print_model_table(models):
    headers = ("MODEL_ID", "TASK", "PRECISION", "QUANT_METHODS", "VARIANTS")
    rows = [
        (
            item.get("model_id", "-"),
            item.get("task", "-"),
            _format_precision(item),
            ",".join(item.get("quant_methods", [])) or "-",
            ",".join(item.get("variants", [])) or "-",
        )
        for item in models
    ]
    widths = [
        max(len(str(row[index])) for row in [headers] + rows)
        for index in range(len(headers))
    ]
    print("  ".join(value.ljust(widths[index]) for index, value in enumerate(headers)))
    for row in rows:
        print(
            "  ".join(
                str(value).ljust(widths[index]) for index, value in enumerate(row)
            )
        )


def run_model_command(request):
    """Execute ``hmatc model --list`` or describe a positional model ID."""

    list_models, describe_model = _load_catalog_api()
    models = get_supported_models(list_models, describe_model)

    if request.kind == "model.list":
        if request.args.json:
            print(json.dumps(models, indent=2, ensure_ascii=False))
        else:
            _print_model_table(models)
        return

    model_by_id = {item["model_id"]: item for item in models}
    model_id = request.args.model_id
    if model_id not in model_by_id:
        logger.fatal(
            f"Unsupported model {model_id!r}. Supported model IDs: "
            f"{sorted(model_by_id)}"
        )
    description = build_hmatc_description(
        model_by_id[model_id], describe_model(model_id)
    )
    if request.args.json:
        print(json.dumps(description, indent=2, ensure_ascii=False))
    else:
        print(yaml.safe_dump(description, sort_keys=False, allow_unicode=True).rstrip())
