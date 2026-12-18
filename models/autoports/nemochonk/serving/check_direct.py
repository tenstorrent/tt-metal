# SPDX-License-Identifier: Apache-2.0
"""Direct B1 generator completions used as a baseline for the HTTP check."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ..reference.fp32 import snapshot_path
from ..tt.cache_size import CacheSize
from ..tt.dispatch import DEFAULT_TRACE_BYTES, ring_option, worker_l1_size
from ..tt.generator import Generator
from .adapter import configure_weights, verify_split, verify_weights
from .check_model import fixtures
from .sampler.reference import VOCAB


def greedy(gen, prompt):
    table = torch.arange(1, gen.pages, dtype=torch.int32).reshape(1, -1)
    scores = gen.prefill([torch.tensor(prompt)], [0], table, [0], gen.cache, [True])
    first = scores[:, 0].argmax(-1, keepdim=True)
    yield int(first[0, 0])
    params = SimpleNamespace(temperature=[0.0], top_k=[VOCAB], top_p=[1.0], min_p=[0.0], seed=[0])
    for pos in range(len(prompt), gen.max_seq_len):
        start = pos == len(prompt)
        out = gen.decode(
            first,
            [pos],
            table,
            gen.cache,
            params,
            enable_trace=True,
            slot_remap=None,
            reload_inputs=start,
            reload_page_table=False,
            reload_sampling_params=start,
            reset_sampling_state=start,
        )
        handles, _ = gen.read_decode_output(out, async_read=False)
        yield int(gen.process_decode_output_host(handles, True)[0, 0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--lengths", type=int, nargs="+", default=[31, 32, 33, 65, 129])
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--generate", type=int, default=12)
    ring_option(p)
    p.add_argument("--trace-bytes", type=int, default=DEFAULT_TRACE_BYTES)
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, default=Path("direct.json"))
    args = p.parse_args()
    torch.set_num_threads(4)
    ids, _ = fixtures(args.goldens)
    assert 0 < min(args.lengths) <= max(args.lengths) <= len(ids)
    assert args.generate > 0 and args.generate + max(args.lengths) <= args.context
    configure_weights()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=args.trace_bytes,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(args.ring_kib),
    )
    try:
        gen = Generator(
            mesh_device=mesh,
            model_path=snapshot_path(),
            max_batch_size=1,
            max_seq_len=args.context,
            cache_dir=args.cache,
        )
        try:
            verify_weights(gen.model)
            blocks = (args.context + 31) // 32
            cache = gen.allocate_kv_cache(blocks + 1, 32)
            if os.getenv("NEMO_DUAL") == "1":
                arena = CacheSize(args.context, 1, bf16_million=os.getenv("NEMO_BF16_MILLION") == "1")
                verify_split(gen.model, cache, arena, (blocks + 1) * 32)
            gen.warmup_prefill(cache)
            gen.warmup_decode(cache, (1,), blocks, False)
            gen.warmup_decode(cache, (1,), blocks, True)
            result = {}
            for n in args.lengths:
                stream = greedy(gen, ids[:n])
                result[n] = [next(stream) for _ in range(args.generate)]
                gen.release_request(0)
                print("direct", n, result[n], flush=True)
            args.out.write_text(json.dumps(result))
        finally:
            gen.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
