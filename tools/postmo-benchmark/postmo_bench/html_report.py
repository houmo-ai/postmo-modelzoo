# Copyright (c) 2026 HOUMO AI
#
# File: html_report.py
# Description:
#   Render benchmark result YAML documents as a self-contained HTML report.
#   Only fields actually present in the result files are rendered;
#   dimensions the benchmark does not measure (reference scores, hardware
#   details, model card data) are shown as an em-dash rather than
#   fabricated.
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
"""Render benchmark result YAML documents as a self-contained HTML report.

Only fields actually present in the result files are rendered; dimensions the
benchmark does not measure (reference scores, hardware details, model card
data) are shown as an em-dash rather than fabricated.
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any

_CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont,
  sans-serif; line-height: 1.7; color: #1a1a2e; background: #fafbfc;
  padding: 2rem; }
.container { max-width: 1080px; margin: 0 auto; background: #fff;
  padding: 2.5rem 3rem; border-radius: 12px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
h1 { font-size: 2rem; color: #16213e; border-bottom: 3px solid #16213e;
  padding-bottom: 0.5rem; margin-bottom: 1.5rem; }
h2 { font-size: 1.4rem; color: #1a1a2e; margin: 2rem 0 1rem;
  padding-left: 0.75rem; border-left: 4px solid #4361ee; }
p { margin-bottom: 1rem; color: #4a4a6a; }
.subtitle { font-size: 1.05rem; color: #6c757d; margin-bottom: 2rem;
  font-style: italic; }
table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.table-wrap { overflow-x: auto; margin: 1.25rem 0 2rem; border-radius: 6px; }
th { background: #f5f5f5; color: #1a1a2e; padding: 0.7rem 0.9rem;
  text-align: left; font-weight: 600; white-space: nowrap; }
td { padding: 0.65rem 0.9rem; border-bottom: 1px solid #e8e8f0;
  vertical-align: top; background: #fff; }
tr:hover td { background: #f0f4ff; }
code { background: #f1f3f6; padding: 0.15rem 0.4rem; border-radius: 4px;
  font-family: 'SF Mono', 'Fira Code', monospace; font-size: 0.88em;
  color: #3a3a5c; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.ok { color: #1a7f37; font-weight: 600; }
.bad { color: #b54708; font-weight: 600; }
details { margin: 0.5rem 0 1.5rem; border: 1px solid #e8e8f0;
  border-radius: 6px; padding: 0.6rem 1rem; background: #fcfcfe; }
summary { cursor: pointer; font-weight: 600; color: #2b2d42; }
pre { white-space: pre-wrap; word-break: break-word; background: #f6f7fb;
  border-radius: 6px; padding: 0.75rem 1rem; font-size: 0.85rem;
  margin: 0.5rem 0 1rem; max-height: 320px; overflow-y: auto; }
.note { background: #e8f4fd; border-left: 4px solid #4361ee;
  padding: 1rem 1.25rem; border-radius: 0 8px 8px 0; margin: 2rem 0;
  font-size: 0.92rem; color: #2a4a6a; }
.footer { margin-top: 3rem; padding-top: 1.5rem;
  border-top: 1px solid #e8e8f0; font-size: 0.85rem; color: #6c757d; }
@media (max-width: 600px) {
  body { padding: 0.5rem; } .container { padding: 1.5rem; }
  table { font-size: 0.8rem; }
}
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _fmt(value: Any, digits: int = 2, dash: str = "—") -> str:
    if value is None:
        return dash
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return _esc(value)


def _fmt_int(value: Any, dash: str = "—") -> str:
    if value is None:
        return dash
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return _esc(value)


def _row(cells: list[str], header: bool = False) -> str:
    tag = "th" if header else "td"
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    body = _row([_esc(h) for h in headers], header=True)
    body += "".join(_row(r) for r in rows)
    return f'<div class="table-wrap"><table>{body}</table></div>'


def _run_name(path: Path, doc: dict[str, Any]) -> str:
    return str(doc.get("label") or path.stem)


def _budget(postmo: dict[str, Any]) -> str:
    dataset = postmo.get("dataset") or {}
    if "output_len" not in dataset:
        return "—"
    value = dataset["output_len"]
    return "EOS (0)" if value == 0 else _fmt_int(value)


def _overview_section(docs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = []
    for path, doc in docs:
        postmo = doc.get("postmo") or {}
        dataset = postmo.get("dataset") or {}
        rows.append([
            _esc(_run_name(path, doc)),
            _esc(dataset.get("name", doc.get("dataset_name", "—"))),
            _esc(doc.get("backend", "—")),
            _esc(doc.get("date", "—")),
            f"{_fmt_int(doc.get('completed'))} / {_fmt_int(doc.get('failed'))}",
            _budget(postmo),
            _esc(doc.get("request_rate") if doc.get("request_rate") is not None else "—"),
            _esc(doc.get("max_concurrency") if doc.get("max_concurrency") is not None else "—"),
            _fmt_int(doc.get("max_concurrent_requests")),
        ])
    return _table(
        ["Run", "Dataset", "Backend", "Date", "OK / Failed",
         "Output budget", "Rate", "Max concurrency", "Peak concurrent"],
        rows,
    )


def _config_section(docs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = []
    for path, doc in docs:
        dataset = (doc.get("postmo") or {}).get("dataset") or {}
        rows.append([
            _esc(_run_name(path, doc)),
            _esc(doc.get("model_id", "—")),
            _esc(doc.get("tokenizer_id", "—")),
            _esc(dataset.get("path", "—")),
            _fmt_int(dataset.get("requested_samples")),
            _esc(dataset.get("skip_chat_template", "—")),
            _fmt_int(dataset.get("num_shots")),
            _esc(doc.get("endpoint_type", "—")),
            _esc(doc.get("burstiness", "—")),
        ])
    return _table(
        ["Run", "Model", "Tokenizer", "Dataset path", "Requested",
         "Skip template", "Shots", "Endpoint", "Burstiness"],
        rows,
    )


def _decode_tps(doc: dict[str, Any]) -> float | None:
    """Pure decode throughput: Σoutput_lens / Σ(E2EL − TTFT) in seconds.

    For the serialized PostMo server, the first-to-last-token window is the
    decode phase, so this excludes queueing and prefill time.
    """
    decode_s = 0.0
    tokens = 0
    for out_len, lat, ttft in zip(
        doc.get("output_lens") or [],
        doc.get("latencies") or [],
        doc.get("ttfts") or [],
        strict=False,
    ):
        if out_len is None or lat is None or ttft is None:
            continue
        window = float(lat) - float(ttft)
        if window <= 0:
            continue
        decode_s += window
        tokens += int(out_len)
    return tokens / decode_s if decode_s > 0 else None


def _performance_section(docs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = []
    for path, doc in docs:
        name = _esc(_run_name(path, doc))
        rows.append([
            name, _fmt(doc.get("duration")),
            _fmt(doc.get("request_throughput")),
            _fmt(doc.get("output_throughput")),
            _fmt(_decode_tps(doc)),
            _fmt(doc.get("total_token_throughput")),
            _fmt_int(doc.get("total_input_tokens")),
            _fmt_int(doc.get("total_output_tokens")),
        ])
    perf = _table(
        ["Run", "Duration (s)", "Req/s", "Output tok/s", "Decode tok/s",
         "Total tok/s", "Input tokens", "Output tokens"],
        rows,
    )
    lat_rows = []
    for path, doc in docs:
        name = _esc(_run_name(path, doc))
        for metric, label in (
            ("ttft", "TTFT"), ("tpot", "TPOT"), ("itl", "ITL"),
            ("e2el", "E2EL"),
        ):
            if doc.get(f"mean_{metric}_ms") is None:
                continue
            lat_rows.append([
                name, label,
                _fmt(doc.get(f"mean_{metric}_ms")),
                _fmt(doc.get(f"median_{metric}_ms")),
                _fmt(doc.get(f"std_{metric}_ms")),
                _fmt(doc.get(f"p99_{metric}_ms")),
            ])
    latency = _table(
        ["Run", "Metric", "Mean (ms)", "Median (ms)", "Std (ms)",
         "P99 (ms)"], lat_rows
    )
    return perf + latency


def _spec_decode_section(docs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = []
    for path, doc in docs:
        if doc.get("spec_decode_num_drafts") is None:
            continue
        rows.append([
            _esc(_run_name(path, doc)),
            _fmt(doc.get("spec_decode_acceptance_rate")),
            _fmt(doc.get("spec_decode_acceptance_length")),
            _fmt_int(doc.get("spec_decode_num_drafts")),
            _fmt_int(doc.get("spec_decode_draft_tokens")),
            _fmt_int(doc.get("spec_decode_accepted_tokens")),
        ])
    if not rows:
        return ""
    return (
        "<h2>Speculative Decoding</h2>"
        + _table(
            ["Run", "Acceptance (%)", "Acceptance length", "Drafts",
             "Draft tokens", "Accepted tokens"],
            rows,
        )
    )


_INVALID_EXTRACTED = -9999999


def _sample_row(sample: dict[str, Any]) -> str:
    label = sample.get("label")
    extracted = sample.get("extracted")
    if "score" in sample:
        # MRCR rows: continuous match ratio gated by prefix echo.
        label = f"n={sample.get('n_needles')}"
        extracted = sample.get("score")
        correct = bool(sample.get("prefix_hit"))
        extracted_text = _fmt(extracted)
    else:
        correct = label is not None and extracted == label
        extracted_text = (
            "INVALID" if extracted == _INVALID_EXTRACTED else _esc(extracted)
        )
    badge = '<span class="ok">✓</span>' if correct else '<span class="bad">✗</span>'
    response = _esc(sample.get("response", ""))
    expected = _esc(sample.get("expected_response", ""))
    return (
        "<tr>"
        f"<td class='num'>{_esc(sample.get('index', '—'))}</td>"
        f"<td class='num'>{_esc(label)}</td>"
        f"<td class='num'>{extracted_text}</td>"
        f"<td>{badge}</td>"
        f"<td class='num'>{_fmt_int(sample.get('output_tokens'))}</td>"
        "<td><details><summary>response</summary>"
        f"<pre>{response}</pre></details>"
        "<details><summary>expected</summary>"
        f"<pre>{expected}</pre></details></td>"
        "</tr>"
    )


def _accuracy_section(docs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = []
    details_blocks = []
    for path, doc in docs:
        ev = (doc.get("postmo") or {}).get("eval")
        if not ev:
            continue
        name = _run_name(path, doc)
        rows.append([
            _esc(name),
            _esc(ev.get("scorer", "—")),
            _fmt_int(ev.get("num_shots")),
            _fmt_int(ev.get("num_questions")),
            _fmt(
                ev.get("accuracy")
                if ev.get("accuracy") is not None
                else ev.get("match_ratio")
            ),
            _fmt(ev.get("invalid_rate")),
        ])
        samples = ev.get("samples") or []
        body = "".join(_sample_row(s) for s in samples)
        details_blocks.append(
            f"<details><summary>{_esc(name)} — {len(samples)} samples</summary>"
            '<div class="table-wrap"><table>'
            "<tr><th>#</th><th>Label</th><th>Extracted</th><th></th>"
            "<th>Out tokens</th><th>Responses</th></tr>"
            f"{body}</table></div></details>"
        )
    if not rows:
        return ""
    return (
        "<h2>Accuracy</h2>"
        + _table(
            ["Run", "Scorer", "Shots", "Questions", "Accuracy",
             "Invalid rate"],
            rows,
        )
        + "".join(details_blocks)
    )


def _postmo_section(docs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = []
    for path, doc in docs:
        postmo = doc.get("postmo") or {}
        prompt_lens = postmo.get("prompt_lens")
        input_lens = doc.get("input_lens") or []
        delta = "—"
        if prompt_lens and input_lens:
            deltas = [
                int(e) - int(c)
                for e, c in zip(prompt_lens, input_lens, strict=False)
                if e is not None
            ]
            if deltas:
                delta = (
                    f"mean {sum(deltas) / len(deltas):+.2f} "
                    f"min {min(deltas):+d} max {max(deltas):+d}"
                )
        stage_times = [s for s in postmo.get("stage_times_ms", []) if s]
        stage = "—"
        if stage_times:
            totals: dict[str, float] = {}
            for scope_map in stage_times:
                for scope, ms in scope_map.items():
                    totals[scope] = totals.get(scope, 0.0) + float(ms)
            stage = ", ".join(
                f"{k} {v:,.2f}" for k, v in sorted(totals.items())
            )
        if delta == "—" and stage == "—":
            continue
        rows.append([_esc(_run_name(path, doc)), _esc(delta), _esc(stage)])
    if not rows:
        return ""
    return (
        "<h2>PostMo Engine Extensions</h2>"
        + _table(
            ["Run", "Engine prefill len delta (tokens)",
             "Stage time totals (ms)"],
            rows,
        )
    )


def render_html(docs: list[tuple[Path, dict[str, Any]]], title: str | None) -> str:
    """Render result documents as one self-contained HTML report."""
    first = docs[0][1]
    heading = title or str(first.get("model_id") or "PostMo Benchmark")
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    model_id = _esc(first.get("model_id") or "—")
    files = ", ".join(_esc(p.name) for p, _ in docs)
    body = [
        f"<h1>{_esc(heading)}</h1>",
        f'<p class="subtitle">PostMo Benchmark Report — '
        f"model {_esc(model_id)}, generated {generated}</p>",
        "<h2>Run Overview</h2>",
        _overview_section(docs),
        "<h2>Configuration</h2>",
        _config_section(docs),
        "<h2>Performance</h2>",
        _performance_section(docs),
        _spec_decode_section(docs),
        _accuracy_section(docs),
        _postmo_section(docs),
        '<div class="note"><strong>Reproducibility:</strong> numbers are '
        "comparable only under matching conditions — same model build, "
        "dataset revision, prompt construction, generation budget and "
        "traffic shape. <em>Decode tok/s</em> = Σoutput tokens ÷ "
        "Σ(E2EL − TTFT), i.e. generation speed inside the decode window, "
        "excluding queueing and prefill. Source files: "
        f"{files}.</div>",
        f'<div class="footer">Generated by postmo_benchmark report '
        f"--html — {generated}</div>",
    ]
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, '
        'initial-scale=1.0">\n'
        f"<title>{_esc(heading)}</title>\n<style>{_CSS}</style>\n"
        "</head>\n<body>\n<div class=\"container\">\n"
        + "\n".join(body)
        + "\n</div>\n</body>\n</html>\n"
    )
