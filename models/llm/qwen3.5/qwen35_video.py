# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_video.py
# Description:
#   Decode video files and sample frames with the native Qwen video processor.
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

"""Video decoding and native Qwen sampling aligned with xh2modelzoo."""

from pathlib import Path
import warnings
from transformers.video_utils import load_video as decode_video


def load_video(processor, video_path):
    path = Path(video_path).expanduser().resolve()
    if path.is_dir():
        import numpy as np
        from PIL import Image
        from transformers.video_utils import VideoMetadata

        paths = [p for p in sorted(path.iterdir())
                 if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}]
        if not paths:
            raise ValueError(f"video frame directory contains no supported images: {path}")
        frames = []
        for frame_path in paths:
            with Image.open(frame_path) as image:
                frames.append(np.asarray(image.convert("RGB")))
        if any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError("video directory frames must have identical dimensions")
        metadata = VideoMetadata(total_num_frames=len(frames), fps=2.0,
                                 frames_indices=list(range(len(frames))))
        return np.stack(frames), metadata
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")

    try:
        # Probe the native library as well as the Python package: a CUDA build
        # can be installed but fail to import on a CPU/XH2-only host.
        from torchcodec.decoders import VideoDecoder  # noqa: F401
    except (ImportError, OSError, RuntimeError) as error:
        try:
            import av  # noqa: F401
        except (ImportError, OSError) as av_error:
            raise ImportError(
                "TorchCodec could not load and CPU video decoding requires PyAV. "
                "Install it with: python -m pip install av"
            ) from av_error
        warnings.warn(
            f"TorchCodec could not load ({type(error).__name__}); "
            "using the CPU PyAV video decoder.",
            RuntimeWarning,
            stacklevel=2,
        )
        backend = "pyav"
    else:
        backend = "torchcodec"
    return decode_video(
        str(path), backend=backend,
        sample_indices_fn=processor.video_processor.sample_frames,
    )
