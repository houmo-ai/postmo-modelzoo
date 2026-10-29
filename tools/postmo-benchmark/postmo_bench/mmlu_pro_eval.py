# Copyright (c) 2026 HOUMO AI
#
# File: mmlu_pro_eval.py
# Description:
#   MMLU-Pro scorer-parity prompts and answer extraction. Prompt
#   construction and the three-stage letter extractor mirror the official
#   TIGER-AI-Lab/MMLU-Pro ``evaluate_from_local.py`` (Apache-2.0): CoT
#   few-shot exemplars come from the validation split filtered to the
#   question's own category, and the initial prompt text matches
#   ``cot_prompt_lib/ initial_prompt.txt`` verbatim. Unlike upstream,
#   responses whose answer letter cannot be extracted count as wrong
#   (surfaced via ``invalid_rate``) instead of being replaced by a random
#   guess.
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
"""MMLU-Pro scorer-parity prompts and answer extraction.

Prompt construction and the three-stage letter extractor mirror the official
TIGER-AI-Lab/MMLU-Pro ``evaluate_from_local.py`` (Apache-2.0): CoT few-shot
exemplars come from the validation split filtered to the question's own
category, and the initial prompt text matches ``cot_prompt_lib/
initial_prompt.txt`` verbatim. Unlike upstream, responses whose answer
letter cannot be extracted count as wrong (surfaced via ``invalid_rate``)
instead of being replaced by a random guess.
"""

from __future__ import annotations

import re
from typing import Any

CHOICES = "ABCDEFGHIJ"
# cot_prompt_lib/initial_prompt.txt, verbatim including trailing newlines;
# the subject replaces "{$}" like upstream's prompt.replace("{$}", subject).
INITIAL_PROMPT = (
    "The following are multiple choice questions (with answers) about {$}. "
    'Think step by step and then finish your answer with "the answer is (X)" '
    "where X is the correct letter choice.\n\n\n"
)


def _drop_na_options(row: dict[str, Any]) -> dict[str, Any]:
    row["options"] = [opt for opt in row["options"] if opt != "N/A"]
    return row


def load_mmlu_pro_data(
    dataset_path: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load MMLU-Pro test and validation rows (N/A options dropped)."""
    from postmo_bench.local_datasets import local_load_dataset

    if dataset_path is None:
        dataset_path = "TIGER-Lab/MMLU-Pro"
    test_rows = [
        _drop_na_options(dict(row))
        for row in local_load_dataset(dataset_path, split="test")
    ]
    val_rows = [
        _drop_na_options(dict(row))
        for row in local_load_dataset(dataset_path, split="validation")
    ]
    return test_rows, val_rows


def _format_cot_example(row: dict[str, Any], include_answer: bool) -> str:
    prompt = f"Question:\n{row['question']}\nOptions:\n"
    for i, opt in enumerate(row["options"]):
        prompt += f"{CHOICES[i]}. {opt}\n"
    if include_answer:
        cot_content = row["cot_content"].replace(
            "A: Let's think step by step.", "Answer: Let's think step by step."
        )
        return prompt + cot_content + "\n\n"
    return prompt + "Answer: Let's think step by step."


def _build_mmlu_pro_prompts(
    num_questions: int,
    num_shots: int = 5,
    dataset_path: str | None = None,
) -> tuple[list[str], list[str]]:
    """Build official-format MMLU-Pro CoT prompts and gold answer letters."""
    if num_questions == 0:
        return [], []
    test_rows, val_rows = load_mmlu_pro_data(dataset_path)
    num_questions = min(num_questions, len(test_rows))

    prompts = []
    labels = []
    for row in test_rows[:num_questions]:
        subject = row["category"]
        shots = [r for r in val_rows if r["category"] == subject][:num_shots]
        prompt = INITIAL_PROMPT.replace("{$}", subject) + "\n"
        for example in shots:
            prompt += _format_cot_example(example, include_answer=True)
        prompt += _format_cot_example(row, include_answer=False)
        prompts.append(prompt)
        labels.append(row["answer"])

    assert all(label in CHOICES for label in labels), "Some labels are invalid"
    return prompts, labels


def extract_mmlu_pro_answer(text: str) -> str | None:
    """Three-stage letter extraction matching the official scorer."""
    match = re.search(r"answer is \(?([A-J])\)?", text)
    if match:
        return match.group(1)
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if match:
        return match.group(1)
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    if match:
        return match.group(0)
    return None
