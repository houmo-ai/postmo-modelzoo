# Copyright (c) 2026 HOUMO AI
#
# File: report.py
# Description:
#   Re-render a saved benchmark result YAML as the `vllm bench serve` stdout
#   table (same layout as the vendored serve.py printer). python -m
#   postmo_bench report results/<file>.yaml [--postmo] `--postmo` appends
#   the postmo-only extension summary (engine prompt lens delta, stage-time
#   totals) after the vllm-compatible table. Existing JSON result files
#   remain readable.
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
"""Re-render a saved benchmark result YAML as the `vllm bench serve`
stdout table (same layout as the vendored serve.py printer).

    python -m postmo_bench report results/<file>.yaml [--postmo]

`--postmo` appends the postmo-only extension summary (engine prompt
lens delta, stage-time totals) after the vllm-compatible table.
Existing JSON result files remain readable.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

_PCT_RE = re.compile(r"^p(\d+(?:\.\d+)?)_([a-z_]+)_ms$")

_METRIC_SECTIONS = (
    ("ttft", "TTFT", "Time to First Token"),
    ("tpot", "TPOT", "Time per Output Token (excl. 1st token)"),
    ("itl", "ITL", "Inter-token Latency"),
    ("e2el", "E2EL", "End-to-end Latency"),
    ("client_queue_time", "Client Queue Time", "Client-side Queueing"),
    (
        "e2el_including_client_queue",
        "E2EL incl. Client Queue",
        "Queue-inclusive End-to-end Latency",
    ),
)


def _header(text: str, char: str = "=") -> None:
    print("{s:{c}^{n}}".format(s=text, n=50, c=char))


def _row(label: str, value: Any, fmt: str = "{:<10.2f}") -> None:
    print("{:<40} ".format(label + ":") + fmt.format(value))


def _pct_rows(result: dict[str, Any], metric: str) -> list[tuple[str, float]]:
    """Ordered (pNN, value) percentile rows stored for one metric."""
    rows = []
    for key, value in result.items():
        match = _PCT_RE.match(key)
        if match and match.group(2) == metric and value is not None:
            word = match.group(1)
            word = str(int(float(word))) if float(word).is_integer() else word
            rows.append((f"P{word}", float(value)))
    return sorted(rows, key=lambda item: float(item[0][1:]))


def render(result: dict[str, Any]) -> None:
    _header(" Serving Benchmark Result ")
    _row("Successful requests", result.get("completed", 0), "{:<10}")
    _row("Failed requests", result.get("failed", 0), "{:<10}")
    max_conc = result.get("max_concurrency")
    if max_conc is not None:
        _row("Maximum request concurrency", max_conc, "{:<10}")
    request_rate = result.get("request_rate")
    try:
        request_rate = float(request_rate)
    except (TypeError, ValueError):
        request_rate = float("inf")
    if not math.isinf(request_rate):
        _row("Request rate configured (RPS)", request_rate)
    _row("Benchmark duration (s)", result.get("duration", 0.0))
    _row("Total input tokens", result.get("total_input_tokens", 0), "{:<10}")
    if "total_output_tokens" in result:
        _row("Total generated tokens", result["total_output_tokens"], "{:<10}")
    _row("Request throughput (req/s)", result.get("request_throughput", 0.0))
    if result.get("request_goodput") is not None:
        _row("Request goodput (req/s)", result["request_goodput"])
    if "output_throughput" in result:
        _row("Output token throughput (tok/s)", result["output_throughput"])
    if result.get("max_output_tokens_per_s") is not None:
        _row("Peak output token throughput (tok/s)", result["max_output_tokens_per_s"])
    if result.get("max_concurrent_requests") is not None:
        _row("Peak concurrent requests", result["max_concurrent_requests"])
    if (result.get("rtfx") or 0.0) > 0.0:
        _row("RTFx (Inverse Real-Time Factor)", result["rtfx"])
    if "total_token_throughput" in result:
        _row("Total token throughput (tok/s)", result["total_token_throughput"])

    for metric, name, header in _METRIC_SECTIONS:
        if result.get(f"mean_{metric}_ms") is None:
            continue
        _header(header, "-")
        _row(f"Mean {name} (ms)", result[f"mean_{metric}_ms"])
        _row(f"Median {name} (ms)", result.get(f"median_{metric}_ms", 0.0))
        for p_word, value in _pct_rows(result, metric):
            _row(f"{p_word} {name} (ms)", value)

    if result.get("spec_decode_num_drafts") is not None:
        _header("Speculative Decoding", "-")
        _row("Acceptance rate (%)", result.get("spec_decode_acceptance_rate", 0.0))
        _row("Acceptance length", result.get("spec_decode_acceptance_length", 0.0))
        _row("Drafts", int(result["spec_decode_num_drafts"]), "{:<10}")
        _row("Draft tokens", int(result.get("spec_decode_draft_tokens", 0)), "{:<10}")
        _row("Accepted tokens", int(result.get("spec_decode_accepted_tokens", 0)), "{:<10}")
        per_pos = result.get("spec_decode_per_position_acceptance_rates") or []
        if per_pos:
            print("Per-position acceptance (%):")
            for i, rate in enumerate(per_pos):
                _row(f"  Position {i}", rate * 100)

    print("=" * 50)


def render_postmo(result: dict[str, Any]) -> None:
    postmo = result.get("postmo")
    if not isinstance(postmo, dict) or not postmo:
        return
    _header(" postmo extensions ", "-")
    prompt_lens = postmo.get("prompt_lens")
    input_lens = result.get("input_lens") or []
    if prompt_lens:
        deltas = [
            int(engine) - int(client)
            for engine, client in zip(prompt_lens, input_lens, strict=False)
            if engine is not None
        ]
        if deltas:
            _row(
                "Engine prefill len delta (tokens)",
                f"mean {sum(deltas) / len(deltas):+.1f} "
                f"min {min(deltas):+d} max {max(deltas):+d}",
                "{:<10}",
            )
    stage_times = [s for s in postmo.get("stage_times_ms", []) if s]
    if stage_times:
        totals: dict[str, float] = {}
        for scope_map in stage_times:
            for scope, ms in scope_map.items():
                totals[scope] = totals.get(scope, 0.0) + float(ms)
        print("Engine stage time totals (ms, summed over requests):")
        for scope in sorted(totals):
            _row(f"  {scope}", totals[scope])
    print("=" * 50)


def _load_result(path: Path, parser: argparse.ArgumentParser) -> dict[str, Any]:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as stream:
        documents = list(yaml.safe_load_all(stream))
    if not documents or not isinstance(documents[-1], dict):
        parser.error(f"{path}: result file must contain a YAML mapping")
    return documents[-1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    parser.add_argument("result_files", type=Path, nargs="+")
    parser.add_argument(
        "--postmo",
        action="store_true",
        help="also print postmo-only extension sections",
    )
    parser.add_argument(
        "--html",
        type=Path,
        metavar="PATH",
        help="write a self-contained HTML report to PATH",
    )
    parser.add_argument(
        "--title",
        metavar="TEXT",
        help="report title for --html (default: model_id of first file)",
    )
    args = parser.parse_args(argv)
    docs = [(p, _load_result(p, parser)) for p in args.result_files]
    for _, result in docs:
        render(result)
        if args.postmo:
            render_postmo(result)
    if args.html:
        from postmo_bench.html_report import render_html

        args.html.write_text(
            render_html(docs, args.title), encoding="utf-8"
        )
        print(f"HTML report written to {args.html}")


if __name__ == "__main__":
    main(sys.argv[1:])
