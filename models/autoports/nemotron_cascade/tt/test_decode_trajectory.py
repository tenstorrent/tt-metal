# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hold long prefill, KV and SSM fixed when attributing paired decode accuracy."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoConfig

import ttnn

from ..reference.compare import compare, replay
from .generator_vllm import PromptCascadeForCausalLM
from .layer import Weights
from .model import weight_tiles


def controls(model):
    recurrent = [i for i, l in enumerate(model.layers) if l["mode"] == "MAMBA"]
    attention = [i for i, l in enumerate(model.layers) if l["mode"] == "ATTENTION"]
    assert recurrent[:3] == [0, 2, 4] and len(recurrent) == 23 and len(attention) == 6
    assert model.folded is not None
    return {
        "original": ([], []),
        "folded": ([], [0]),
        "attention": ([], attention),
        "early": (recurrent[1:3], recurrent[:3]),
        "both": (recurrent[1:3], recurrent[:3] + attention),
        "qkv": (attention, []),
        "gqa": (attention, attention),
        "early_qkv": (recurrent[1:3] + attention[:2], recurrent[:3] + attention[:2]),
        "wide": (recurrent[1:3] + attention, recurrent[:3] + attention),
        "dense": (recurrent[1:] + attention, recurrent + attention),
    }


def select(variant):
    up, down = variant
    os.environ["CASCADE_DECODE_UP"] = ",".join(map(str, up))
    os.environ["CASCADE_DECODE_DOWN"] = ",".join(map(str, down))


@torch.inference_mode()
def run(mesh, fixture):
    cfg = AutoConfig.from_pretrained(Weights().path, local_files_only=True)
    select(([], []))
    adapter = PromptCascadeForCausalLM.initialize_vllm_model(cfg, mesh, 16, 1048576)
    try:
        pages = adapter.get_max_tokens_all_users() // 128 + 16
        cache = adapter.allocate_kv_cache((pages, 1, 128, 128), None, 6)
        g = adapter.generator
        m = g.model
        variants = controls(m)
        for key, v in variants.items():
            print("Warm paired decode", key, flush=True)
            select(v)
            m.warmup(1)
        select(variants["original"])
        g.prepare_traces([1], sample=False)
        # Compile everything before capturing. Each variant reads the
        # same persistent inputs, scratch and cache through its own trace.
        for key, v in variants.items():
            select(v)
            print("Pair trace", key, json.dumps(weight_tiles(m)), flush=True)
            m._trace(1, True)
            m.traces["paired", key] = m.traces.pop((1, True))
        golden = torch.load(fixture, mmap=True, weights_only=True)
        start = int(golden["positions"][0])
        cold = None
        for key in ["original", *variants]:
            select(variants[key])
            m.traces[1, True] = m.traces.pop(("paired", key))
            try:
                first = cold is None
                hits = g.prefix.hits
                restore = 0 if first else g.prefix.clip(golden["tokens"], start)
                if not first:
                    assert restore == start // 128 * 128 > 0
                t0 = time.perf_counter()
                result = replay(adapter, cache, golden, 1024, restore=restore)
                elapsed = time.perf_counter() - t0
                assert g.prefix.hits == hits + int(not first)
                if not first:
                    torch.testing.assert_close(result[0], cold[0], atol=0, rtol=0)
                    if key == "original":
                        torch.testing.assert_close(result, cold, atol=0, rtol=0)
                label = "cold" if first else key
                if first:
                    cold = result
                torch.save(result, f"{fixture.stem}-{label}.pt")
                stats = compare(result, golden, aggregate=True)
                print(json.dumps(dict(paired=label, restored=restore, seconds=elapsed, **stats)), flush=True)
            finally:
                m.traces["paired", key] = m.traces.pop((1, True))
    finally:
        adapter.release_persistent_capture()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=192000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        run(device, args.fixture)
    finally:
        ttnn.close_mesh_device(device)
