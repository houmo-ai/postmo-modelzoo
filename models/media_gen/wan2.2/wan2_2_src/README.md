# Vendored Wan2.2 subset

This directory contains the minimal A14B T2V/I2V source subset required by
the Merak Wan2.2 quantization adapter and HMONNX demo runtime.

- Upstream: https://github.com/Wan-Video/Wan2.2
- Local source snapshot: `imodelzoo/models/media_gen/wan2.2/Wan2.2-main`
- License: Apache License 2.0
- Package: `wan2_2_src`
- License copy: `wan2_2_src/LICENSE`

The original Alibaba Wan Team copyright headers are retained. Package
initializers and imports were adapted by HOUMO AI so the subset is
self-contained and does not require a separate `Wan2.2-main` checkout.

Included functionality is limited to the A14B T2V/I2V configuration, model
definitions, schedulers, tokenization and video output needed by `ptq.py` and
`demo.py`. The upstream float pipelines and their FSDP/sequence-parallel
helpers are not included. S2V, Animate, and TI2V are also not included.

`distributed.util.get_world_size` is retained as a single-process compatibility
shim because the installed legacy HMONNX package imports that symbol while it
is initialized. No FSDP, all-to-all, or sequence-parallel implementation is
included.
