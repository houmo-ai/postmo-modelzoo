# Copyright (c) 2026 HOUMO AI
#
# File: __main__.py
# Description:
#   Entry point for local benchmarks, HTTP service, and HTTP benchmarks.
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
"""Entry point for local benchmarks, HTTP service, and HTTP benchmarks."""

from __future__ import annotations

import sys

_USAGE = """\
usage: python -m postmo_bench llm local [options]   # in-process benchmark
       python -m postmo_bench llm serve [options]   # persistent HTTP service
       python -m postmo_bench llm bench [options]   # HTTP benchmark client
       python -m postmo_bench report <result.yaml> [--postmo]
"""


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "llm":
        mode = argv[1] if len(argv) > 1 else None
        if mode in {"local", "serve", "bench"}:
            if any(arg in {"-h", "--help"} for arg in argv[2:]):
                from postmo_bench.cli_help import make_parser

                make_parser(mode).parse_args(["--help"])
                return
            if mode == "serve":
                from postmo_bench.cli import run_server

                run_server(argv[2:])
                return
            from postmo_bench.cli import run_llm

            run_llm(mode, argv[2:])
            return
        if mode == "eval":
            print(
                "'llm eval' was removed: use 'llm bench --dataset <name>' — "
                "datasets send scorer-parity prompts and responses are "
                "scored into result['postmo']['eval'] (v1: gsm8k only).",
                file=sys.stderr,
            )
            sys.exit(2)
        print(_USAGE, file=sys.stderr)
        sys.exit(2)
    if argv and argv[0] == "serve":
        print(
            "'serve' moved: use 'llm serve' to start the HTTP service, "
            "'llm bench' to benchmark an endpoint, or 'llm local' for "
            "in-process benchmarking.",
            file=sys.stderr,
        )
        sys.exit(2)
    if argv and argv[0] == "report":
        from postmo_bench.report import main as report_main

        report_main(argv[1:])
        return
    if argv and argv[0] in {"-h", "--help"} or not argv:
        print(_USAGE)
        return
    print(f"unknown command {argv[0]!r}", file=sys.stderr)
    print(_USAGE, file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
