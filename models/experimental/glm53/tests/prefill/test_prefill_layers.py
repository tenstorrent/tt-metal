# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 prefill on one Wormhole Galaxy, real weights: a range of layers against the host references of
``tools/make_prefill_reference.py`` (GLM53_PREFILL_REF, default ~/.cache/glm53_prefill_ref/t5120).

    GLM53_PREFILL_LAYERS=7 pytest models/experimental/glm53/tests/prefill/test_prefill_layers.py -s

GLM53_PREFILL_FIRST_LAYER starts further in, on a layer with its own indexer (0, 1, 2, 6, 10, ...). It then reads its
input from GLM53_PREFILL_INPUT, which an earlier run wrote with GLM53_PREFILL_OUTPUT, or else from the reference. So one
Galaxy can check both halves of the model, one after the other. A range ending on layer 77 also compares next tokens.

GLM53_PREFILL_TP8=1 runs on one 8-chip column of the Galaxy, a stage of the pipeline-parallel prefill: every chip holds
the whole chunk's tokens and an eighth of their hidden size.

Each layer is measured twice: free-running, on the device's own previous output, and forced, on the reference input.
"""

import json
import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger
from safetensors import safe_open

import ttnn
from models.common.utility_functions import comp_pcc, is_wormhole_b0
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from models.experimental.glm53.reference.checkpoint import default_snapshot_dir
from models.experimental.glm53.tt.prefill_handoff import read_prefill_caches, save

REF = Path(os.environ.get("GLM53_PREFILL_REF", Path.home() / ".cache/glm53_prefill_ref/t5120"))
LAYERS = int(os.environ.get("GLM53_PREFILL_LAYERS", 7))
FIRST = int(os.environ.get("GLM53_PREFILL_FIRST_LAYER", 0))
INPUT = os.environ.get("GLM53_PREFILL_INPUT")
OUTPUT = os.environ.get("GLM53_PREFILL_OUTPUT")
DUMP = os.environ.get("GLM53_PREFILL_DUMP")  # a directory for every layer's device tensors
RECORD = os.environ.get("GLM53_PREFILL_RECORD") == "1"  # log the PCCs, do not assert them
CHUNK = 5120
CACHE_LEN = 61440  # whole chunks, and every slot starts on DRAM bank 0 (a multiple of 12 banks x 32 rows x 32 chips)
GALAXY = (8, 4)
TP8 = os.environ.get("GLM53_PREFILL_TP8") == "1"
MESH, SP_AXIS = ((8, 1), 1) if TP8 else (GALAXY, 0)
LINKS = int(os.environ.get("GLM53_PREFILL_LINKS", 4 if TP8 else 2))  # dispatch between chips has cores for 2
DIMS = (3, 2) if TP8 else (2, 3)  # the tensor dimension each mesh axis splits
CACHE_PCC = 0.99
OUTPUT_PCC = 0.97


def next_tokens(hidden):
    """Greedy next token at every position, from the last layer's output (on the host)."""
    snapshot = default_snapshot_dir()
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name):
        with safe_open(snapshot / index[name], "pt") as f:
            return f.get_tensor(name).float()

    return (rms_norm(hidden, tensor("model.norm.weight"), 1e-5) @ tensor("lm_head.weight").t()).argmax(-1)


@pytest.mark.skipif(not is_wormhole_b0(), reason="the glm_5_3_wh adapter")
@pytest.mark.skipif(not REF.exists(), reason="no host references")
@pytest.mark.timeout(0)
@pytest.mark.parametrize("mesh_device", [GALAXY], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        torus_xy_device_params(
            fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE,
            worker_l1_size=WH_WORKER_L1_SIZE,
            l1_small_size=GLM53Config.L1_SMALL_SIZE,
        )
    ],
    indirect=True,
)
def test_prefill_layers(mesh_device, monkeypatch):
    if TP8:
        mesh_device = mesh_device.create_submeshes(ttnn.MeshShape(*MESH))[0]
    adapter = get_adapter("glm_5_3_wh")
    tokens = torch.load(REF / "tokens.pt").flatten().tolist()
    assert len(tokens) == CHUNK
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = CACHE_LEN
    hf_config.mla_row_attention = os.environ.get("GLM53_PREFILL_ROW_ATTENTION", "1" if TP8 else "0") == "1"
    params = PrefillRunParams(
        mesh_shape=MESH,
        sp_axis=SP_AXIS,
        tp_axis=1 - SP_AXIS,
        num_layers=LAYERS,
        first_layer_idx=FIRST,
        is_first_rank=FIRST == 0,
        is_last_rank=True,
        max_seq_len=CACHE_LEN,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,  # every pick of every token fits on one chip: dispatch cannot drop any
        num_links=LINKS,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=adapter.weight_cache_path(MESH, SP_AXIS),
        tp_shard_kv=True,
        overlap_shared_expert_with_dispatch=False,
    )
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    layers = range(FIRST, FIRST + LAYERS)
    refs = {i: torch.load(REF / f"layer_{i:02d}.pt", mmap=True) for i in layers}
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=DIMS, mesh_shape=MESH)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=DIMS, mesh_shape=MESH)

    def write(hidden, device_tensor):
        host = ttnn.from_torch(
            hidden[None, None].to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
        )
        ttnn.copy_host_to_device_tensor(host, device_tensor)

    def run(first_input, tap=None):
        x = runtime.make_chunk_input(tokens)
        if FIRST:
            write(first_input, x)
        ttnn.synchronize_device(mesh_device)
        runtime._on_layer_hidden = tap
        t0 = time.perf_counter()
        runtime.prefill_chunk(x, caches, slot_id=0, actual_start=0, actual_end=CHUNK)
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - t0) * 1000

    free, forced = {}, {}

    def tap_free(layer, h):
        free[layer] = ttnn.to_torch(h, mesh_composer=composer)[0, 0].float()

    def tap_forced(layer, h):
        out = ttnn.to_torch(h, mesh_composer=composer)[0, 0].float()
        forced[layer] = comp_pcc(refs[layer]["output"].float(), out)
        if DUMP:
            torch.save(out.to(torch.bfloat16), Path(DUMP) / f"forced_{layer:02d}.pt")
        write(refs[layer]["output"], h)

    if DUMP:  # the forced pass's residual between the attention and the FFN

        def ffn_half(block, x, _run=TtPrefillBlock._ffn_half, **kwargs):
            if runtime._on_layer_hidden is tap_forced:
                mid = ttnn.to_torch(x, mesh_composer=composer)[0, 0]
                torch.save(mid.clone(), Path(DUMP) / f"mid_{block.mla.layer_idx:02d}.pt")
            return _run(block, x, **kwargs)

        monkeypatch.setattr(TtPrefillBlock, "_ffn_half", ffn_half)

    first_input = torch.load(INPUT) if INPUT else refs[FIRST]["input"]
    run(first_input, tap_free)
    cached = read_prefill_caches(caches, mesh_device, hf_config, layers, CHUNK, CHUNK)
    run(refs[FIRST]["input"], tap_forced)
    logger.info(f"{LAYERS} layers, {CHUNK} tokens: {run(first_input):.0f} ms")
    if OUTPUT:
        torch.save(free[layers[-1]].to(torch.bfloat16), OUTPUT)

    if DUMP:
        for layer in layers:
            torch.save({"output": free[layer].to(torch.bfloat16)}, Path(DUMP) / f"free_{layer:02d}.pt")
        save(cached, DUMP)

    failures = []
    for layer in layers:
        ref = refs[layer]
        row = {
            "output": comp_pcc(ref["output"].float(), free[layer], OUTPUT_PCC),
            "forced": forced[layer],
            "kv": comp_pcc(ref["kv"].float(), cached[layer]["kv"].float(), CACHE_PCC),
        }
        if "index_keys" in ref:
            row["index_keys"] = comp_pcc(ref["index_keys"].float(), cached[layer]["index_keys"].float(), CACHE_PCC)
        logger.info(f"layer {layer}: " + ", ".join(f"{k} {float(v[1]):.5f}" for k, v in row.items()))
        failures += [(layer, k, v[1]) for k, v in row.items() if not v[0]]
    if layers[-1] == GLM53Config.NUM_LAYERS - 1:
        want, got = next_tokens(refs[layers[-1]]["output"].float()), next_tokens(free[layers[-1]])
        logger.info(f"next tokens: {(want == got).float().mean().item():.4f} agree, last {want[-1]} vs {got[-1]}")
    assert RECORD or not failures, failures
