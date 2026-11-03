#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# fmt: off
"""Run DeepSeek-V4 Flash prefill and decode on XH2.

Host masks, compressor transitions and the optional CSA index validity follow
xh2_deepseek_demo.py. Cache sharing and the single-turn loop follow demo2.py.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
import yaml
import tcim_lite as tcim

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'utils' / 'python'))
from houmo_engine.perf import PerfTracker

# 解析产物目录、设备和生成参数。
perf = PerfTracker.create(enabled=True)
parser = argparse.ArgumentParser(description=__doc__)
source = parser.add_mutually_exclusive_group()
source.add_argument('--model', help='compiled artifact directory')
source.add_argument('-c', '--config', help='HMATC configuration')
parser.add_argument('-d', '--device', default='0,1,2,3', help='comma-separated device IDs')
parser.add_argument('--question', default='你好，请介绍下存算一体的技术优势。')
parser.add_argument('--thinking', action='store_true')
parser.add_argument('--max-new-tokens', type=int, default=128)
parser.add_argument('--context-length', type=int, default=0, help='prompt plus output limit; 0 uses the graph capacity')
args = parser.parse_args()

devices = [int(item.strip()) for item in args.device.split(',')]
if not devices or min(devices) < 0 or len(devices) != len(set(devices)):
    raise ValueError('device IDs must be unique non-negative integers')
if args.max_new_tokens <= 0:
    raise ValueError('max-new-tokens must be positive')
if args.context_length < 0:
    raise ValueError('context-length must be non-negative')
if args.model:
    model_dir = Path(args.model).expanduser().resolve()
else:
    config_path = Path(args.config or Path(__file__).resolve().parent / 'configs/deepseek-v4-flash-0731.yml').expanduser()
    with config_path.open(encoding='utf-8') as f:
        config = yaml.safe_load(f)
    target = config.get('target') or os.getenv('HOUMO_TARGET') or 'xh2'
    if target != 'xh2':
        raise ValueError(f'unsupported target: {target}')
    model_dir = (Path(os.getenv('HMATC_SAVE_DIR') or config.get('save_dir') or './output').expanduser() / target).resolve()

# 单芯使用 HMM，多芯使用 HMMS；两个阶段从同一产物目录加载。
extension = '.hmms' if len(devices) > 1 else '.hmm'
prefill_paths = list(model_dir.glob(f'*_prefill{extension}'))
decode_paths = list(model_dir.glob(f'*_decode{extension}'))
if len(prefill_paths) != 1 or len(decode_paths) != 1:
    raise FileNotFoundError(f'expected one prefill and one decode model in {model_dir}: {prefill_paths}, {decode_paths}')

# tokenizer 和 embedding 随 hmquant 发布，在主机侧完成分词和 embedding。
perf.start('llm.init')
tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir / 'hmquant/hf_config'), trust_remote_code=True, use_fast=True)
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
if isinstance(pad_id, (list, tuple, set)):
    pad_id = next(iter(pad_id), None)
if pad_id is None:
    pad_id = 0
pad_id = int(pad_id)
eos_id = tokenizer.eos_token_id
if isinstance(eos_id, (list, tuple, set)):
    eos_ids = {int(item) for item in eos_id}
elif eos_id is not None:
    eos_ids = {int(eos_id)}
else:
    eos_ids = set()
embedding = torch.load(model_dir / 'hmquant/quant_embedding.pt', map_location='cpu', weights_only=False)
if isinstance(embedding, dict):
    embedding = embedding['weight']
elif isinstance(embedding, torch.nn.Embedding):
    embedding = embedding.weight.data
embedding = embedding.reshape(-1, 4096).contiguous()
prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': args.question}], tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
input_ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].reshape(-1).tolist()
if not input_ids:
    raise ValueError('prompt produced no tokens')

def names_of(model, outputs=False):
    getter = model.get_output_name if outputs else model.get_input_name
    count = model.get_num_outputs() if outputs else model.get_num_inputs()
    return {getter(i).removesuffix('.hmcc.format'): getter(i) for i in range(count)}

# prefill 和 decode 共用权重管理器。
manager = tcim.runtime.DevManager(devices=devices, backend_name='Xh2HalBackend')
option = tcim.runtime.Option(option=tcim.runtime.WeightManager(device=manager))
prefill = tcim.runtime.load(str(prefill_paths[0]), option=option)
prefill_inputs = names_of(prefill)
prefill_outputs = names_of(prefill, outputs=True)
# 每层输入分为持久 KV cache 和 compressor state：
# layer_N_swa_kv_input：近期 token 的滑窗缓存，43 层都有。
# layer_N_main_input：CSA/HCA 的压缩历史缓存；layer_N_index_k_input：CSA 索引缓存。
# layer_N_main_kv_state_input / main_score_state_input：主 compressor 的跨调用状态。
# layer_N_index_kv_state_input / index_score_state_input：CSA 索引 compressor 的跨调用状态。
# 0、1 层为 SWA；2、4、…、42 层为 CSA；3、5、…、41 层为 HCA。
# 105 个持久缓存由 prefill 和 decode 共享；124 个 state 使用输入/输出双缓冲。
cache_keys = [name for name in prefill_inputs if name.startswith('layer_') and name.endswith('_input') and not name.endswith('_state_input')]
state_keys = [name for name in prefill_inputs if name.startswith('layer_') and name.endswith('_state_input')]
if len(cache_keys) != 105 or len(state_keys) != 124:
    raise ValueError(f'unexpected DeepSeek cache inputs: {len(cache_keys)} persistent, {len(state_keys)} state')
# decode 的共享缓存不再分配内存，绑定到 prefill 的设备缓存。
option.set_dummy_tensors([prefill_inputs[name] for name in cache_keys])
decode = tcim.runtime.load(str(decode_paths[0]), option=option)
decode_inputs = names_of(decode)
decode_outputs = names_of(decode, outputs=True)
for name in cache_keys:
    pre_info = prefill.get_input_info(prefill_inputs[name])
    dec_info = decode.get_input_info(decode_inputs[name])
    if tuple(pre_info.shape) != tuple(dec_info.shape) or pre_info.dtype != dec_info.dtype:
        raise ValueError(f'prefill/decode cache mismatch: {name}')
    decode.set_dev_input(decode_inputs[name], prefill.get_dev_input(prefill_inputs[name]))
    prefill.get_dev_input(prefill_inputs[name]).set_zero()
# 复用 prefill 已分配的输入/输出作为两块 state 缓冲；运行完成后交换绑定。
# 两阶段的布局必须兼容，才能在交接时继续使用同一对设备缓冲。
state_buffers = {}
for name in state_keys:
    output = name.removesuffix('_input') + '_output'
    current = prefill.get_dev_input(prefill_inputs[name])
    alternate = prefill.get_dev_output(prefill_outputs[output])
    if current.device != alternate.device:
        raise ValueError(f'state input/output device mismatch: {name}')
    reference = current.info
    signature = (tuple(reference.shape), reference.dtype, tuple(reference.stride), reference.format, reference.mem_size)
    for model, inputs, outputs in ((prefill, prefill_inputs, prefill_outputs), (decode, decode_inputs, decode_outputs)):
        for info in (model.get_input_info(inputs[name]), model.get_output_info(outputs[output])):
            if (tuple(info.shape), info.dtype, tuple(info.stride), info.format, info.mem_size) != signature:
                raise ValueError(f'prefill/decode state buffer layout mismatch: {name}')
    if (tuple(alternate.info.shape), alternate.info.dtype, tuple(alternate.info.stride), alternate.info.format, alternate.info.mem_size) != signature:
        raise ValueError(f'state output buffer layout mismatch: {name}')
    state_buffers[name] = (current, alternate)
    # 初始 kv state 为 0；score state 使用 FP16 最小有限值。
    shape = tuple(prefill.get_input_info(prefill_inputs[name]).shape)
    prefill.set_input(prefill_inputs[name], np.full(shape, -65504.0 if name.endswith('score_state_input') else 0.0, dtype=np.float16))
perf.end('llm.init')

# 从编译产物的输入形状确定 chunk、压缩容量和上下文上限。
chunk_length = int(prefill.get_input_info(prefill_inputs['input_1']).shape[1])
csa_capacity = int(prefill.get_input_info(prefill_inputs['layer_2_index_k_input']).shape[-2])
hca_capacity = int(prefill.get_input_info(prefill_inputs['layer_3_main_input']).shape[-2])
graph_context = min(csa_capacity * 4, hca_capacity * 128)
context_length = args.context_length or graph_context
if context_length <= 0 or context_length > graph_context:
    raise ValueError(f'context-length must be in (0, {graph_context}]')
if len(input_ids) + args.max_new_tokens > context_length:
    raise ValueError('prompt and output exceed the configured context length')
# 图编译可能去掉未使用的 csa_index_validity；两边都有才下发。
has_index_validity = 'csa_index_validity' in prefill_inputs and 'csa_index_validity' in decode_inputs
color = sys.stdout.isatty()
cyan = '\033[36m' if color else ''
magenta = '\033[35m' if color else ''
reset = '\033[0m' if color else ''
print(f'Loaded devices={args.device} chunk={chunk_length} context={context_length} index_validity={has_index_validity}')
print(f'prompt tokens={len(input_ids)} pad={pad_id} eos={sorted(eos_ids)}')
print(f'{cyan}Q: {args.question}{reset}')
print(f'{magenta}A: ', end='', flush=True)

def set_host(model, names, past, new, ids, embeds):
    # input_1：当前 token 的 embedding，FP16；prefill [1, 256, 4096]，decode [1, 1, 4096]。
    model.set_input(names['input_1'], embeds)
    # input_ids：当前 token ID，INT32；prefill [1, 256]，decode [1, 1]，也用于模型内的 hash-MoE 路由。
    model.set_input(names['input_ids'], ids)
    # 以下输入均为 INT32 [1]：
    # valid_length：本次调用前已处理的 token 数；current_length：本次有效 token 数，不含 padding。
    # last_token_index：本次最后一个有效 token 的下标，用于选择输出 logits 的位置。
    # csa_write_start / hca_write_start：压缩缓存写入起点，分别按 4 / 128 的压缩比例计算。
    for name, value in (('valid_length', past), ('current_length', new), ('last_token_index', new - 1), ('csa_write_start', past // 4), ('hca_write_start', past // 128)):
        model.set_input(names[name], np.asarray([value], dtype=np.int32))
    # FP16 加法 mask 中 0 表示可见，-65504 表示屏蔽；padding 和未来位置不可见。
    # 压缩历史在前，SWA 后缀在后；可见的压缩条目数随当前位置增长。
    # swa_attention_mask：近期滑窗；prefill [1, 1, 256, 384]，decode [1, 1, 1, 128]。
    # csa_attention_mask：CSA top-512 + 滑窗；prefill [1, 1, 256, 896]，decode [1, 1, 1, 640]。
    # hca_attention_mask：HCA 压缩历史 + 滑窗；压缩前缀长度取自图的 HCA 缓存容量。
    length = int(model.get_input_info(names['swa_attention_mask']).shape[-2])
    local_width = int(model.get_input_info(names['swa_attention_mask']).shape[-1])
    csa_width = int(model.get_input_info(names['csa_attention_mask']).shape[-1])
    hca_mask_width = int(model.get_input_info(names['hca_attention_mask']).shape[-1])
    # CSA 固定选取 top-512；HCA 使用产物的实际缓存容量，两者后面均拼接当前阶段的 SWA。
    csa_topk = 512
    if csa_width != csa_topk + local_width or hca_mask_width != hca_capacity + local_width:
        raise ValueError(f'attention mask/cache width mismatch: swa={local_width}, csa={csa_width}, hca={hca_mask_width}, hca_capacity={hca_capacity}')
    swa = np.full((1, 1, length, local_width), -65504.0, dtype=np.float16)
    csa = np.full((1, 1, length, csa_width), -65504.0, dtype=np.float16)
    hca = np.full((1, 1, length, hca_mask_width), -65504.0, dtype=np.float16)
    retained = min(past, 127)
    for row in range(new):
        first = max(0, retained + row - 127)
        last = min(local_width, retained + row + 1)
        swa[0, 0, row, first:last] = 0.0
        csa[0, 0, row, :min(csa_topk, (past + row + 1) // 4)] = 0.0
        hca[0, 0, row, :min(hca_capacity, (past + row + 1) // 128)] = 0.0
        csa[0, 0, row, csa_topk:] = swa[0, 0, row, :csa_width - csa_topk]
        hca[0, 0, row, hca_capacity:] = swa[0, 0, row, :hca_mask_width - hca_capacity]
    for name, value in (('swa_attention_mask', swa), ('csa_attention_mask', csa), ('hca_attention_mask', hca)):
        model.set_input(names[name], value)
    # csa_index_validity：FP16 [1, length, capacity]，1 表示该压缩槽已有历史。
    if has_index_validity:
        validity_shape = tuple(int(item) for item in model.get_input_info(names['csa_index_validity']).shape)
        index_validity = np.zeros(validity_shape, dtype=np.float16)
        capacity = validity_shape[-1]
        for row in range(min(new, validity_shape[-2])):
            index_validity[..., row, :min(capacity, (past + row + 1) // 4)] = 1.0
        model.set_input(names['csa_index_validity'], index_validity)
    # CSA 的 ratio 为 4，HCA 为 128；以下控制输入由 past 和 new 在主机侧计算。
    # *_compressor_validity：FP16 向量，标记本次固定形状输出中的有效压缩条目。
    # *_compressor_new_count：INT32 [1]，本次新增的有效压缩条目数。
    # *_compressor_offset：INT32 [1]，当前位置到下一个压缩边界的偏移。
    # *_compressor_phase_indices：INT32，每个输入位置在压缩周期中的相位。
    for kind, ratio in (('csa', 4), ('hca', 128)):
        count = (past + new) // ratio - past // ratio
        validity_shape = tuple(int(item) for item in model.get_input_info(names[f'{kind}_compressor_validity']).shape)
        phase_shape = tuple(int(item) for item in model.get_input_info(names[f'{kind}_compressor_phase_indices']).shape)
        validity = np.zeros(validity_shape, dtype=np.float16)
        validity.flat[:min(count, validity.size)] = 1.0
        phases = ((np.arange(int(np.prod(phase_shape)), dtype=np.int32) + past) % ratio).reshape(phase_shape)
        model.set_input(names[f'{kind}_compressor_validity'], validity)
        model.set_input(names[f'{kind}_compressor_new_count'], np.asarray([count], dtype=np.int32))
        model.set_input(names[f'{kind}_compressor_offset'], np.asarray([ratio - past % ratio], dtype=np.int32))
        model.set_input(names[f'{kind}_compressor_phase_indices'], phases)

# 先分块执行 prefill，处理完整输入后逐 token 执行 decode。
past = 0
next_id = None
generated = []
pending = []
perf.start('llm.e2e')
perf.start('llm.ttft')
ttft_active = True
try:
    while True:
        is_prefill = past < len(input_ids)
        model = prefill if is_prefill else decode
        names = prefill_inputs if is_prefill else decode_inputs
        outputs = prefill_outputs if is_prefill else decode_outputs
        length = chunk_length if is_prefill else 1
        current_ids = input_ids[past:past + length] if is_prefill else [next_id]
        new = len(current_ids)
        stage = 'prefill' if is_prefill else 'decode'
        ids = np.full((1, length), pad_id, dtype=np.int32)
        ids[0, :new] = current_ids
        with perf.scope(f'llm.{stage}.embedding'):
            embeds = torch.nn.functional.embedding(torch.from_numpy(ids), embedding).to(torch.float16).numpy()
        with perf.scope(f'llm.{stage}.set_input'):
            set_host(model, names, past, new, ids, embeds)
        with perf.scope(f'llm.{stage}.infer'):
            model.run(sync=False)
            model.sync()
        # sync 完成后，最新输出成为下次输入，旧输入成为下次输出，无需复制 state。
        with perf.scope(f'llm.{stage}.state'):
            for name in state_keys:
                output = name.removesuffix('_input') + '_output'
                previous, current = state_buffers[name]
                state_buffers[name] = (current, previous)
                model.set_dev_input(names[name], current)
                model.set_dev_output(outputs[output], previous)
            if is_prefill and past + new >= len(input_ids):
                # decode 延续 prefill 的最新 state，并使用同一对独立缓冲。
                for name in state_keys:
                    output = name.removesuffix('_input') + '_output'
                    current, alternate = state_buffers[name]
                    decode.set_dev_input(decode_inputs[name], current)
                    decode.set_dev_output(decode_outputs[output], alternate)
        past += new
        if is_prefill and past < len(input_ids):
            continue
        # 贪心选择下一个 token；遇到 EOS 或达到输出长度时结束。
        with perf.scope(f'llm.{stage}.sample'):
            next_id = int(model.get_output(outputs['logits']).to_host().numpy().astype(np.float32).argmax(-1).flat[0])
        if is_prefill:
            perf.end('llm.ttft')
            ttft_active = False
        if next_id in eos_ids:
            break
        generated.append(next_id)
        # 暂存不完整的字节片段，避免流式输出半个字符。
        pending.append(next_id)
        text = tokenizer.decode(pending, skip_special_tokens=True)
        if not text.endswith('�'):
            print(f'{magenta}{text}', end='', flush=True)
            pending.clear()
        if len(generated) >= args.max_new_tokens or past >= context_length:
            break
    if pending:
        print(f'{magenta}{tokenizer.decode(pending, skip_special_tokens=True)}', end='', flush=True)
    print(reset)
finally:
    if ttft_active:
        perf.end('llm.ttft')
    perf.end('llm.e2e')
perf.set_metrics('llm', input_tokens=len(input_ids), output_tokens=len(generated), decode_tokens=max(0, len(generated) - 1))
perf.print_summary()
