# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check device allocator headroom for the static 1M hybrid cache and traces."""

import json
import logging
from types import SimpleNamespace

import torch

from ..serving.launch import CHECKPOINT
from ..tt import configuration
from ..tt.decoder.variants import cache_planes, float_history
from ..tt.generator_vllm import VOCAB
from ..tt.hybrid import Inkling2ForCausalLM
from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, VISIT_COUNT

CONTEXT = 1048576
BATCH = 16
BLOCKS = 9232
TRACE_BYTES = 512 << 20
PAYLOAD = BLOCKS * BUFFER_COUNT * (131072 + 3072 + 55296)


def run(mesh):
    import ttnn

    def memory(stage):
        ttnn.synchronize_device(mesh)
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        result = {
            key: int(getattr(view, key))
            for key in (
                "num_banks",
                "total_bytes_per_bank",
                "total_bytes_allocated_per_bank",
                "total_bytes_free_per_bank",
                "largest_contiguous_bytes_free_per_bank",
            )
        }
        result["allocated_bytes"] = result["total_bytes_allocated_per_bank"] * view.num_banks
        result["free_bytes"] = result["total_bytes_free_per_bank"] * view.num_banks
        print(stage, json.dumps(result, sort_keys=True), flush=True)
        return result

    flags = configuration.SERVING_VARIANT
    raw_bytes = 12 * 128 * (4 if float_history(flags) else 2)
    planes = sum(cache_planes(flags, v) for v in range(0, VISIT_COUNT, GROUPS))
    required = BLOCKS * (planes * BLOCK * 128 * 2 + BUFFER_COUNT * (raw_bytes + 2 * 3 * 2304 * 4))
    assert required >= PAYLOAD
    print(f"{CONTEXT=} {BATCH=} {BLOCKS=} {configuration.TRACE_BYTES=} {required=}", flush=True)
    memory("mesh")
    config = SimpleNamespace(inkling_checkpoint=str(CHECKPOINT), vocab_size=VOCAB, inkling_standin=False)
    model = Inkling2ForCausalLM.initialize_vllm_model(config, mesh, BATCH, CONTEXT)
    try:
        loaded = memory("backbone")
        specs = [((BLOCKS, 2, BLOCK, 128), torch.bfloat16, i // GROUPS) for i in range(VISIT_COUNT)]
        cache = model.allocate_kv_cache_per_layer(specs)
        if len(cache) != VISIT_COUNT or len({id(c) for c in cache}) != BUFFER_COUNT:
            raise AssertionError("Unexpected physical cache sharing")
        allocated = memory("cache_and_plans")
        if allocated["allocated_bytes"] - loaded["allocated_bytes"] < required:
            raise AssertionError("Observed allocation smaller than the planned payload")
        model.warmup_model_prefill(kv_cache=cache, can_sample_on_device=False, enable_trace=False)
        for trace in (False, True):
            model.warmup_model_decode(
                kv_cache=cache, max_batch_size=BATCH, num_blocks=BLOCKS, can_sample_on_device=True, enable_trace=trace
            )
            memory("captured" if trace else "eager")
        # Touch the final physical IDs on all six groups. Position zero
        # exercises allocation and replay independently of long prefill.
        pages = torch.zeros(BATCH, GROUPS, CONTEXT // BLOCK, dtype=torch.int32)
        pages[:, :, 0] = torch.arange(BLOCKS - BATCH * GROUPS, BLOCKS).reshape(BATCH, GROUPS)
        tables = list(pages.unbind(1)) * BUFFER_COUNT
        logits = model.decode_forward(
            tokens=torch.arange(BATCH, dtype=torch.int32)[:, None],
            start_pos=torch.zeros(BATCH, dtype=torch.int32),
            kv_cache=cache,
            page_table=tables[0],
            page_tables_per_layer=tables,
            enable_trace=True,
        )
        if logits.shape != (BATCH, 1, VOCAB) or not torch.isfinite(logits).all():
            raise AssertionError("Invalid logits for last physical pages")
        memory("replayed")
        print("Hybrid static allocation, capture and final physical pages passed", flush=True)
    finally:
        model.release_persistent_capture()


def main(run=run, *, trace_bytes=TRACE_BYTES, small_l1=24576, worker_l1=1368 * 1024):
    import ttnn

    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=small_l1, worker_l1_size=worker_l1, trace_region_size=trace_bytes
    )
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main(trace_bytes=configuration.TRACE_BYTES, small_l1=configuration.SMALL_L1, worker_l1=configuration.WORKER_L1)
