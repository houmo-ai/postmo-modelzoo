# Copyright (c) 2026 HOUMO AI
#
# File: demo_reload_visual.py
# Description:
#   MiniCPM-V 4.7 demo with temporary visual loading and local-state ping-pong.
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

"""MiniCPM-V demo with temporary visual loading and local-state ping-pong."""

import gc
import time

import tcim_lite as tcim

from demo import HmMiniCPMV47, _resolve_args, get_args


class HmMiniCPMV47ReloadVisual(HmMiniCPMV47):
    """Release the visual model before LLM inference to make room for ping-pong."""

    def __init__(self, *, vision_path, ndevice: int = 1, **kwargs):
        self._vision_path = vision_path
        self._device_ids = list(range(ndevice))
        self._vision_manager = None
        self._vision_weight_manager = None
        super().__init__(vision_path=None, ndevice=ndevice, **kwargs)

    def _bind_caches(self) -> None:
        prefill_outputs = self._output_names(self.prefill)
        decode_outputs = self._output_names(self.decode)
        self._local_state_buffers = {}
        self._local_state_outputs = {}
        self._local_state_active = {}

        for index in range(self.prefill.get_num_inputs()):
            name = self.prefill.get_input_name(index)
            if "model_layers" in name:
                self.decode.set_dev_input(name, self.prefill.get_dev_input(name))
                continue

            if "conv_cache" in name:
                output = name.replace("past_conv_cache_", "conv_cache_out_")
            elif "recurrent_state" in name:
                output = name.replace("past_recurrent_state_", "recurrent_state_out_")
            else:
                continue

            if output not in prefill_outputs and output not in decode_outputs:
                continue
            first = self.prefill.get_dev_input(name)
            self._local_state_buffers[name] = (first, first.clone(auto_copy=False))
            self._local_state_outputs[name] = output
            self._local_state_active[name] = 0

        self._rebind_local_states()

    def _rebind_local_states(self) -> None:
        prefill_outputs = self._output_names(self.prefill)
        decode_outputs = self._output_names(self.decode)
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            input_tensor = buffers[active]
            output_tensor = buffers[1 - active]
            output = self._local_state_outputs[name]
            self.prefill.set_dev_input(name, input_tensor)
            self.decode.set_dev_input(name, input_tensor)
            if output in prefill_outputs:
                self.prefill.set_dev_output(output, output_tensor)
            if output in decode_outputs:
                self.decode.set_dev_output(output, output_tensor)

    def _commit_local_states(self, model) -> None:
        produced = self._output_names(model)
        for name, output in self._local_state_outputs.items():
            if output in produced:
                self._local_state_active[name] = 1 - self._local_state_active[name]
        self._rebind_local_states()

    def clear_session(self) -> None:
        for name, buffers in self._local_state_buffers.items():
            for tensor in buffers:
                tensor.buffer().memset(0)
            self._local_state_active[name] = 0
        self._rebind_local_states()

    def _run(self, model):
        model.run()
        model.sync()
        if model is self.prefill or model is self.decode:
            self._commit_local_states(model)
        return model.get_output(model.get_output_name(0)).numpy()

    def _load_visual(self) -> None:
        if self.vision is not None:
            return
        if self._vision_path is None:
            raise RuntimeError("image input requires a vision model")

        started = time.perf_counter()
        self._vision_manager = tcim.runtime.DevManager(self._device_ids, "Xh2HalBackend")
        self._vision_weight_manager = tcim.runtime.WeightManager(self._vision_manager)
        self.vision = tcim.runtime.load(
            str(self._vision_path),
            option=tcim.runtime.Option(self._vision_weight_manager),
        )
        self.timings["load_vision"] = time.perf_counter() - started

    def _unload_visual(self) -> None:
        if self.vision is None:
            return
        self.vision = None
        self._vision_weight_manager = None
        self._vision_manager = None
        gc.collect()

    def _merge_vision(self, input_ids, embeds, vision_outputs) -> None:
        super()._merge_vision(input_ids, embeds, vision_outputs)
        self._unload_visual()

    def generate(self, prompt: str, *, images=None, **kwargs):
        has_images = bool(images)
        if has_images:
            self._load_visual()
        try:
            yield from super().generate(prompt, images=images, **kwargs)
        finally:
            self._unload_visual()


def main() -> None:
    args = _resolve_args(get_args().parse_args())
    model = HmMiniCPMV47ReloadVisual(
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        vision_path=args.vision_path if args.image_path else None,
        embedding_path=args.embedding_path,
        tokenizer_path=args.tokenizer_dir,
        downsample_mode=args.downsample_mode,
        max_slice_nums=args.max_slice_nums,
        ndevice=args.ndevice,
        do_sample=not args.greedy,
        temperature=args.temperature,
        seed=args.seed,
    )
    print(f"\033[1;95m\nQ: {args.question}\nA: ", end="", flush=True)
    emitted = ""
    for text in model.generate(
        args.question,
        images=args.image_path,
        max_new_tokens=args.max_new_tokens,
        system_prompt=args.system_prompt,
        enable_thinking=args.enable_thinking,
    ):
        print(f"\033[1;95m{text[len(emitted):]}", end="", flush=True)
        emitted = text
    print()
    if args.perf:
        model.print_perf()


if __name__ == "__main__":
    main()
