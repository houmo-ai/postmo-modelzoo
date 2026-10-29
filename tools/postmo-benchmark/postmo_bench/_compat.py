# Copyright (c) 2026 HOUMO AI
#
# File: _compat.py
# Description:
#   Compatibility shims for the vendored vLLM benchmark code. Provides the
#   small surface of vLLM internals that the vendored files import,
#   implemented on top of transformers / huggingface_hub / stdlib only.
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
"""Compatibility shims for the vendored vLLM benchmark code.

Provides the small surface of vLLM internals that the vendored files import,
implemented on top of transformers / huggingface_hub / stdlib only.
"""

from __future__ import annotations

import argparse
import base64 as _stdlib_base64
import gc
import logging
from contextlib import contextmanager
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger("postmo_bench")


def init_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# argparse / misc utils
# ---------------------------------------------------------------------------


class FlexibleArgumentParser(argparse.ArgumentParser):
    """Subset of vllm.utils.argparse_utils.FlexibleArgumentParser.

    The vendored benchmark code only needs ArgumentParser behavior; config-file
    support is intentionally not provided.
    """


def join_host_port(host: str, port: int) -> str:
    return f"{host}:{port}"


def freeze_gc_heap() -> None:
    gc.freeze()


def is_mistral_tokenizer(tokenizer: Any) -> bool:
    return False


def get_adapter_absolute_path(lora_path: str) -> str:
    return lora_path


# ---------------------------------------------------------------------------
# PlaceholderModule (vllm.utils.import_utils)
# ---------------------------------------------------------------------------


class _PlaceholderBase:
    def __init__(self, name: str) -> None:
        self._name = name

    def placeholder_attr(self, attr_path: str) -> "_PlaceholderAttr":
        return _PlaceholderAttr(self._name, attr_path)


class _PlaceholderAttr:
    def __init__(self, module: str, attr_path: str) -> None:
        self._module = module
        self._attr_path = attr_path

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise ImportError(
            f"Optional module '{self._module}' is not installed; "
            f"cannot use '{self._attr_path}'."
        )


class PlaceholderModule(_PlaceholderBase):
    """Stand-in for an optional dependency that is not installed.

    Any attribute access returns a callable that raises ImportError, so module
    level ``try: import x / except ImportError: x = PlaceholderModule('x')``
    keeps working like upstream.
    """

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        return _PlaceholderAttr(self._name, item)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


@runtime_checkable
class TokenizerLike(Protocol):
    """Protocol matching the pieces of vllm TokenizerLike the benchmarks use."""

    def __call__(self, text: str, **kwargs: Any) -> Any: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def all_special_ids(self) -> list[int]: ...

    def num_special_tokens_to_add(self) -> int: ...

    def encode(self, text: str, **kwargs: Any) -> list[int]: ...

    def decode(self, token_ids: Any, **kwargs: Any) -> str: ...

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str: ...


class HFTokenizerWrapper:
    """Wrap a transformers tokenizer with the TokenizerLike surface."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def __call__(self, text: str, **kwargs: Any) -> Any:
        return self._tokenizer(text, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._tokenizer, item)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size

    @property
    def all_special_ids(self) -> list[int]:
        return list(self._tokenizer.all_special_ids)

    @property
    def bos_token_id(self) -> int | None:
        return self._tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int | None:
        return self._tokenizer.eos_token_id

    def num_special_tokens_to_add(self) -> int:
        return self._tokenizer.num_special_tokens_to_add(pair=False)

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return self._tokenizer.encode(text, **kwargs)

    def decode(self, token_ids: Any, **kwargs: Any) -> str:
        return self._tokenizer.decode(token_ids, **kwargs)

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
        return self._tokenizer.apply_chat_template(conversation, **kwargs)


def get_tokenizer(
    tokenizer_name: str,
    *args: Any,
    tokenizer_mode: str = "auto",
    trust_remote_code: bool = False,
    **kwargs: Any,
) -> HFTokenizerWrapper:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, trust_remote_code=trust_remote_code
    )
    return HFTokenizerWrapper(tokenizer)


def tokenizer_or_none(
    name: str | None, **kwargs: Any
) -> HFTokenizerWrapper | None:
    if name is None:
        return None
    return get_tokenizer(name, **kwargs)


# ---------------------------------------------------------------------------
# Multimodal helpers
# ---------------------------------------------------------------------------

MultiModalDataDict = dict[str, Any]


def convert_image_mode(image: Any, mode: str) -> Any:
    return image.convert(mode)


def get_audio_duration(*args: Any, **kwargs: Any) -> float:
    import librosa

    return float(librosa.get_duration(*args, **kwargs))


def fetch_image(image_url: str) -> Any:
    import io

    import requests
    from PIL import Image

    if image_url.startswith("data:image"):
        import base64 as b64

        _, encoded = image_url.split(",", 1)
        return Image.open(io.BytesIO(b64.b64decode(encoded)))
    if image_url.startswith(("http://", "https://")):
        resp = requests.get(image_url, timeout=30)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content))
    return Image.open(image_url)


def encode_image_url(image: Any, *, image_format: str = "PNG") -> str:
    import io

    buf = io.BytesIO()
    image.save(buf, format=image_format)
    return "data:image/{};base64,{}".format(
        image_format.lower(),
        _stdlib_base64.b64encode(buf.getvalue()).decode("utf-8"),
    )


# ---------------------------------------------------------------------------
# LoRA stub
# ---------------------------------------------------------------------------


class LoRARequest:
    """Minimal stub matching vllm.lora.request.LoRARequest constructor usage."""

    def __init__(
        self,
        lora_name: str,
        lora_int_id: int | None = None,
        lora_path: str = "",
        **kwargs: Any,
    ) -> None:
        self.lora_name = lora_name
        self.lora_int_id = lora_int_id if lora_int_id is not None else 0
        self.lora_path = lora_path
        self.lora_local_path = lora_path
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __repr__(self) -> str:
        return (
            f"LoRARequest(lora_name={self.lora_name!r}, "
            f"lora_int_id={self.lora_int_id!r}, lora_path={self.lora_path!r})"
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, LoRARequest)
            and self.lora_name == other.lora_name
            and self.lora_path == other.lora_path
        )

    def __hash__(self) -> int:
        return hash((self.lora_name, self.lora_path))


# ---------------------------------------------------------------------------
# HF hub
# ---------------------------------------------------------------------------


def hf_api() -> Any:
    from huggingface_hub import HfApi

    return HfApi()


# ---------------------------------------------------------------------------
# vllm config stub
# ---------------------------------------------------------------------------


@contextmanager
def default_vllm_config():
    yield
