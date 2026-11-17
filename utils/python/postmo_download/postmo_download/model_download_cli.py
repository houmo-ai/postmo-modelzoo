#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: model_download_cli.py
# Description:
#   Command-line interface for querying, downloading, and verifying models.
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

"""CLI entry point for the houmo-examples model download service."""

import argparse
import json
import os
import sys
from dataclasses import replace
from typing import List, Optional, Sequence

from .artifact import ModelArtifact, QueryCriteria, RegistryResult
from .common import parse_context_length
from .model_config import resolve_model_config
from .model_download import (
    ModelDownloadError,
    ModelDownloadService,
    effective_version,
    pull_modelscope,
    verify_receipt,
)
from .model_publish import (
    ModelPublishError,
    build_publish_url,
    package_hmm_directory,
    publish_hmm_archive,
    resolve_archive_upload_spec,
    resolve_custom_archive_spec,
    resolve_publish_spec,
)
from .hmm_naming import normalize_quant_type
from .registry import (
    JFROG_REPO,
    OSS_REPO,
    ArtifactRegistryClient,
    RegistryError,
)

TABLE_COLUMNS = (
    ("ID", None),
    ("MODEL_NAME", "model_name"),
    ("MODEL_SIZE", "model_size"),
    ("TARGET", "target"),
    ("VERSION", "version"),
    ("QUANT_TYPE", "quant_type"),
    ("PREFILL_LEN", "prefill_len"),
    ("CONTEXT_LEN", "context_len"),
    ("BATCH", "batch"),
    ("DEVICE", "device"),
    ("CORE", "core"),
    ("SUFFIX", "suffix"),
    ("FILE_SIZE", "total_size"),
)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="postmo-download",
        description="Query, download, verify, and publish houmo-examples model resources.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    query = commands.add_parser("query", help="query HMM model candidates")
    _add_registry_arguments(query)
    _add_query_arguments(query)
    query.add_argument("--format", choices=("table", "json"), default="table")

    pull = commands.add_parser(
        "pull", help="download an HMM, ModelScope model, or file"
    )
    _add_registry_arguments(pull, include_modelscope=True)
    _add_query_arguments(pull)
    pull.add_argument("--repo-id", default="")
    pull.add_argument(
        "--path",
        default="",
        help="exact JFrog/OSS path for a raw or auxiliary file",
    )
    pull.add_argument("--revision", default="")
    pull.add_argument("--ignore-patterns", action="append", default=[])
    pull.add_argument("--id", type=int, default=None)
    pull.add_argument("--download-dir", default="")
    pull.add_argument("--extract-dir", default="")
    pull.add_argument("--non-interactive", action="store_true")

    verify = commands.add_parser("verify", help="verify a downloaded model")
    verify.add_argument("--path", required=True)

    publish = commands.add_parser(
        "publish", help="package an HMM directory and upload it to JFrog"
    )
    publish_source = publish.add_mutually_exclusive_group(required=True)
    publish_source.add_argument(
        "--hmm-dir", help="HMM directory to package or locate an existing package"
    )
    publish_source.add_argument(
        "--archive-path",
        help="existing ZIP archive to upload directly; requires --upload-url",
    )
    publish.add_argument("--model-dir", default="")
    publish.add_argument("--config", default="")
    publish.add_argument("--name", "--model-name", dest="name", default="")
    publish.add_argument("--size", "--model-size", dest="size", default="")
    publish.add_argument("--target", default=os.getenv("HOUMO_TARGET", ""))
    publish.add_argument("--version", default=os.getenv("HOUMO_VERSION", ""))
    publish.add_argument("--quant-type", default="")
    publish.add_argument("--prefill-len", type=int, default=None)
    publish.add_argument("--context-len", type=parse_context_length, default=None)
    publish.add_argument("--batch", type=int, default=None)
    publish.add_argument("--device", type=int, default=None)
    publish.add_argument("--core", type=int, default=None)
    publish.add_argument("--hmm-suffix", default="")
    publish.add_argument("--output-dir", default="")
    publish.add_argument("--archive-name", default="")
    destination = publish.add_mutually_exclusive_group()
    destination.add_argument(
        "--repository-url",
        default="",
        help="JFrog model repository root; standard model directories are appended",
    )
    destination.add_argument(
        "--upload-url",
        default="",
        help=(
            "JFrog destination directory or complete .zip URL; only the selected "
            "archive name is appended to a directory URL"
        ),
    )
    publish.add_argument("--overwrite", action="store_true")
    publish.add_argument(
        "--upload-timeout", type=float, default=43200,
        help="upload response timeout in seconds (default: 43200, 12 hours)",
    )
    mode = publish.add_mutually_exclusive_group()
    mode.add_argument("--pack-only", action="store_true")
    mode.add_argument("--upload-only", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = create_parser().parse_args(arguments)
    try:
        if args.command == "query":
            return _run_query(args)
        if args.command == "pull":
            return _run_pull(args)
        if args.command == "verify":
            return _run_verify(args)
        if args.command == "publish":
            _run_publish(args)
            return 0
        raise ValueError(f"unsupported command: {args.command}")
    except RegistryError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 3
    except (ModelDownloadError, ModelPublishError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _run_query(args: argparse.Namespace) -> int:
    if args.source == "modelscope":
        raise ValueError("model query does not support --source modelscope")
    criteria = _criteria_from_args(args)
    service = _service(args)
    _print_repository_source(service, file=sys.stderr if args.format == "json" else None)
    result = service.query(criteria, save=True)
    _print_result(result, args.format)
    return 0


def _run_pull(args: argparse.Namespace) -> int:
    _validate_pull_args(args)
    if args.source == "modelscope":
        if args.repo_id:
            destinations = [
                pull_modelscope(
                    args.repo_id,
                    download_dir=args.download_dir,
                    revision=args.revision,
                    ignore_patterns=args.ignore_patterns,
                )
            ]
        else:
            service = ModelDownloadService(None)
            destinations = service.pull_model_dir(
                resource_type="raw",
                model_dir=args.model_dir,
                config_path=args.config,
                model_name=args.name,
                model_size=args.size,
                download_dir=args.download_dir,
                extract_dir=args.extract_dir,
                ignore_patterns=args.ignore_patterns,
                revision=args.revision,
            )
        for destination in destinations:
            print(f"Downloaded ModelScope model to: {destination}")
        return 0

    service = _service(args)
    _print_repository_source(service)
    if args.path:
        destination = service.pull_file(
            args.path,
            download_dir=args.download_dir,
            extract_dir=args.extract_dir,
            model_dir=args.model_dir,
        )
        if args.extract_dir and _is_archive_name(args.path):
            print(f"Extracted repository archive to: {destination}")
        else:
            print(f"Downloaded repository file to: {destination}")
        return 0

    if args.model_dir:
        config = resolve_model_config(
            args.model_dir, args.config, args.name, args.size, args.quant_type
        )
        criteria = _apply_query_overrides(
            config.hmm_criteria(args.target, effective_version(args.version)), args
        )
        if not args.non_interactive and args.id is None:
            return _interactive_pull(
                service,
                criteria,
                args,
                model_dir=str(config.model_dir),
            )
        destination = service.pull_hmm(
            criteria,
            selected_id=args.id,
            download_dir=args.download_dir,
            extract_dir=args.extract_dir,
            non_interactive=args.non_interactive,
            model_dir=str(config.model_dir),
        )
        print(f"Extracted HMM model to: {destination}")
        return 0
    criteria = _criteria_from_args(args)
    if not args.non_interactive and args.id is None:
        return _interactive_pull(service, criteria, args)
    destination = service.pull_hmm(
        criteria,
        selected_id=args.id,
        download_dir=args.download_dir,
        extract_dir=args.extract_dir,
        non_interactive=args.non_interactive,
    )
    print(f"Extracted HMM model to: {destination}")
    return 0


def _print_repository_source(service: ModelDownloadService, *, file=None) -> None:
    source, repository_url = service.repository_info()
    print(f"Repository source: {source} ({repository_url})", file=file, flush=True)


def _is_archive_name(path: str) -> bool:
    return (
        path.lower()
        .split("?", 1)[0]
        .endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz"))
    )


def _interactive_pull(
    service: ModelDownloadService,
    criteria: QueryCriteria,
    args: argparse.Namespace,
    model_dir: str = "",
) -> int:
    result = service.query(criteria, save=False)
    if not result.artifacts:
        raise ModelDownloadError("no matching model artifacts")
    # Interactive mode is an explicit user-selection flow even when the
    # query happens to return a single candidate.
    _print_table(result.artifacts)
    selected = _prompt_for_artifact(result.artifacts)
    destination = service.transfer_artifact(
        selected,
        resource_type="hmm",
        download_dir=args.download_dir,
        extract_dir=args.extract_dir,
        model_dir=model_dir,
    )
    print(f"Extracted HMM model to: {destination}")
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    errors = verify_receipt(args.path)
    if errors:
        for error in errors:
            print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Verification succeeded: {args.path}")
    return 0


def _run_publish(args: argparse.Namespace) -> None:
    archive_upload = args.archive_path is not None
    if archive_upload:
        if not args.archive_path.strip():
            raise ModelPublishError("--archive-path cannot be empty or whitespace")
        if args.archive_name.strip():
            raise ModelPublishError(
                "--archive-name cannot be used with --archive-path; "
                "specify the remote filename in a complete --upload-url"
            )
        if args.pack_only:
            raise ModelPublishError("--archive-path cannot be used with --pack-only")
        if not args.upload_url.strip():
            raise ModelPublishError("--archive-path requires --upload-url")
        spec = resolve_archive_upload_spec(args.archive_path)
    else:
        if not args.hmm_dir or not args.hmm_dir.strip():
            raise ModelPublishError("--hmm-dir cannot be empty or whitespace")
        custom_archive = bool(args.archive_name.strip() and args.upload_url.strip())
        if custom_archive:
            spec = resolve_custom_archive_spec(
                args.hmm_dir, args.archive_name, args.output_dir
            )
        else:
            spec = resolve_publish_spec(
                hmm_dir=args.hmm_dir,
                model_dir=args.model_dir,
                config_path=args.config,
                model_name=args.name,
                model_size=args.size,
                target=args.target,
                version=args.version,
                quant_type=args.quant_type,
                prefill_len=args.prefill_len,
                context_len=args.context_len,
                batch=args.batch,
                device=args.device,
                core=args.core,
                hmm_suffix=args.hmm_suffix,
                output_dir=args.output_dir,
                archive_name=args.archive_name,
            )
    upload_url = build_publish_url(
        spec,
        repository_url=args.repository_url,
        upload_url=args.upload_url,
    )
    mode = (
        "upload-only"
        if args.upload_only or archive_upload
        else "pack-only" if args.pack_only else "pack+upload"
    )
    print(f"Mode: {mode}")
    if not archive_upload:
        print(f"HMM directory: {spec.hmm_dir}")
    print(f"Archive path: {spec.archive_path}")
    if not args.pack_only:
        print(f"JFrog destination: {upload_url}")
    if not args.upload_only and not archive_upload:
        package_hmm_directory(spec, overwrite=args.overwrite)
        print(f"Packaged HMM archive: {spec.archive_path}")
    if args.pack_only:
        return
    result = publish_hmm_archive(
        spec,
        repository_url=args.repository_url,
        upload_url=args.upload_url,
        overwrite=args.overwrite,
        upload_timeout=args.upload_timeout,
    )
    if result.already_exists:
        print(
            f"JFrog artifact already exists with identical content: {result.upload_url}"
        )
    else:
        print(f"Uploaded HMM archive to: {result.upload_url}")


def _service(args: argparse.Namespace) -> ModelDownloadService:
    explicit_registry_url = (
        args.registry_url
        or os.getenv("POSTMO_MODEL_REPOSITORY_URL", "")
        or os.getenv("POSTMO_MODEL_REGISTRY_URL", "")
    )
    registry_url = explicit_registry_url
    if not explicit_registry_url and args.source == "jfrog":
        configured_jfrog = os.getenv("HOUMO_MODELZOO_URL", "").strip()
        registry_url = (
            configured_jfrog if "artifactory" in configured_jfrog else JFROG_REPO
        )
    elif not explicit_registry_url and args.source == "oss":
        registry_url = OSS_REPO
    token = args.registry_token or os.getenv("POSTMO_REGISTRY_TOKEN", "")
    client = ArtifactRegistryClient(
        registry_url,
        token=token,
        timeout=args.registry_timeout,
        source_hint=args.source if args.source in ("jfrog", "oss") else "",
    )
    return ModelDownloadService(client)


def _validate_pull_args(args: argparse.Namespace) -> None:
    if args.repo_id and args.source != "modelscope":
        raise ValueError("--repo-id requires --source modelscope")
    if args.source == "modelscope":
        if args.path:
            raise ValueError("--source modelscope cannot be combined with --path")
        if not args.repo_id and not args.model_dir:
            raise ValueError("--source modelscope requires --repo-id or --model-dir")
        if args.id is not None:
            raise ValueError("--id is only valid for HMM downloads")
        return
    if args.path:
        conflicting = bool(
            args.repo_id
            or args.name
            or args.size
            or args.artifact_size
            or args.id is not None
        )
        if conflicting:
            raise ValueError(
                "--path cannot be combined with --repo-id, model filters, or --id"
            )


def _criteria_from_args(args: argparse.Namespace) -> QueryCriteria:
    if args.model_dir:
        config = resolve_model_config(
            args.model_dir, args.config, args.name, args.size, args.quant_type
        )
        criteria = config.hmm_criteria(args.target, effective_version(args.version))
        return _apply_query_overrides(criteria, args)
    if not args.name:
        raise ValueError("HMM query requires --name")
    return QueryCriteria(
        artifact_type="hmm",
        model_name=args.name,
        model_size=args.size,
        target=args.target,
        version=effective_version(args.version),
        quant_type=normalize_quant_type(args.quant_type),
        quant_type_explicit=bool(args.quant_type),
        prefill_len=args.prefill_len,
        context_len=_context_length(args.context_len),
        batch=args.batch,
        device=args.device,
        core=args.core,
        all_versions=args.version.strip().lower() == "all",
    )


def _apply_query_overrides(
    criteria: QueryCriteria, args: argparse.Namespace
) -> QueryCriteria:
    values = {
        "model_name": args.name or criteria.model_name,
        "model_size": args.artifact_size or args.size or criteria.model_size,
        "target": args.target or criteria.target,
        "version": effective_version(args.version) or criteria.version,
        "quant_type": normalize_quant_type(args.quant_type) if args.quant_type else criteria.quant_type,
        "quant_type_explicit": bool(args.quant_type) or criteria.quant_type_explicit,
        "prefill_len": (
            args.prefill_len if args.prefill_len is not None else criteria.prefill_len
        ),
        "context_len": (
            _context_length(args.context_len)
            if args.context_len is not None
            else criteria.context_len
        ),
        "batch": args.batch if args.batch is not None else criteria.batch,
        "device": args.device if args.device is not None else criteria.device,
        "core": args.core if args.core is not None else criteria.core,
        "all_versions": args.version.strip().lower() == "all",
    }
    return replace(criteria, **values)


def _add_registry_arguments(
    parser: argparse.ArgumentParser, include_modelscope: bool = False
) -> None:
    sources = (
        ("auto", "jfrog", "oss", "modelscope")
        if include_modelscope
        else (
            "auto",
            "jfrog",
            "oss",
        )
    )
    parser.add_argument(
        "--source",
        choices=sources,
        default="auto",
        help="repository source; ModelScope must be selected explicitly",
    )
    parser.add_argument(
        "--modelzoo-url",
        "--registry-url",
        dest="registry_url",
        default="",
        help="override the auto-selected JFrog or OSS model repository",
    )
    parser.add_argument("--registry-token", default="")
    parser.add_argument("--registry-timeout", type=float, default=15.0)


def _add_query_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", default="")
    parser.add_argument("--size", default="")
    parser.add_argument(
        "--artifact-size",
        default="",
        help="override only the remote HMM model size after config selection",
    )
    parser.add_argument("--target", default=os.getenv("HOUMO_TARGET", ""))
    parser.add_argument("--version", default="")
    parser.add_argument("--quant-type", default="")
    parser.add_argument("--prefill-len", type=int, default=None)
    parser.add_argument("--context-len", default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--core", type=int, default=None)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--config", default="")


def _print_result(result: RegistryResult, output_format: str) -> None:
    if output_format == "json":
        print(
            json.dumps(
                {
                    "catalog_revision": result.catalog_revision,
                    "artifacts": [
                        {"id": index, **artifact.to_dict()}
                        for index, artifact in enumerate(result.artifacts)
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    _print_table(result.artifacts)


def _print_table(artifacts: Sequence[ModelArtifact]) -> None:
    rows: List[List[str]] = []
    for index, artifact in enumerate(artifacts):
        row = []
        for _, attribute in TABLE_COLUMNS:
            if attribute is None:
                value = str(index)
            elif attribute == "total_size":
                value = (
                    _format_size(artifact.total_size) if artifact.total_size else "N/A"
                )
            else:
                raw_value = getattr(artifact, attribute)
                value = "N/A" if raw_value in (None, "") else str(raw_value)
                if value == "0" and attribute in {
                    "prefill_len",
                    "context_len",
                    "batch",
                    "device",
                    "core",
                }:
                    value = "N/A"
            if value == "":
                value = "N/A"
            row.append(value)
        rows.append(row)
    widths = [len(column[0]) for column in TABLE_COLUMNS]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row)]
    print(
        "  ".join(name.ljust(width) for (name, _), width in zip(TABLE_COLUMNS, widths))
    )
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))


def _prompt_for_artifact(artifacts: Sequence[ModelArtifact]) -> ModelArtifact:
    while True:
        try:
            selected = int(input(f"Select model ID [0-{len(artifacts) - 1}]: "))
        except EOFError as error:
            raise ModelDownloadError(
                "interactive model selection requires stdin; use "
                "--non-interactive with --id"
            ) from error
        except ValueError:
            print("Invalid model ID.")
            continue
        if 0 <= selected < len(artifacts):
            return artifacts[selected]
        print("Invalid model ID.")


def _context_length(value: Optional[str]) -> Optional[int]:
    if value is None or value == "":
        return None
    return parse_context_length(value)


def _format_size(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{value} B"


if __name__ == "__main__":
    raise SystemExit(main())
