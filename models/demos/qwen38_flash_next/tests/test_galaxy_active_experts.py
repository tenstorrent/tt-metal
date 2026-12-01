# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""On the device: the routed expert matmuls of a decode step read only the experts some dispatched token
selected (MoEConfig.active_experts: ttnn.matmul_active_groups on the mask of tt/fused/expert_mask.py).

test_active_expert_matmuls (one chip, and the Galaxy (8, 4) with fabric on): the mask program and the gate / up / down
matmuls on dispatch metadata that selects 16, 12, 10, 9, 8, 4 and 1 of a chip's 16 experts (scattered slots; on the
Galaxy every chip gets the ids of its own experts), Flash-Next shapes, random bfp4 weights, 32 dispatched rows, the
tuned decode programs. The mask is compared with its host reference, the selected experts' outputs with the dense
path's (the same matmuls without a mask: the same kernels, so the same bits); then the traced time per call
(test_decode_matmul_sweep's method) of the mask, of one gate matmul, of the down matmul, of the whole chain and of
the dense chain:

  pytest -s models/demos/qwen38_flash_next/tests/test_galaxy_active_experts.py -k matmuls | grep ACTIVE_MATMULS

test_active_expert_matmuls_replay_alternating_masks (one chip and the Galaxy): one captured trace of the mask and the
three matmuls, replayed on dispatch metadata that alternates between two disjoint halves of a chip's experts, no
local expert and all of them: every replay's mask and selected experts' outputs must be those of that metadata alone.

test_active_expert_matmuls_verify_rows (Galaxy): the same chain at a speculative verify step's 64 / 96 / 128 dispatched
rows, where the gate / up matmuls move from the default program to the tuned 1D program over all rows to take the mask.

test_active_experts_moe_in_trace (Galaxy): the serving MoE (512 experts, bfp4) with the switch on against the same MoE
without, at a decode step's and a verify step's rows, eager and captured in a trace that is replayed on new inputs, so
the selected experts change between replays of the same programs.

test_active_mask_on_dispatched_tokens (Galaxy): inside the decode MoE, the mask of every chip against the host
reference on the dispatch metadata that chip holds.
"""

import dataclasses
import json
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, _num_devices, parametrize_galaxy, pcc, per_device
from models.demos.qwen38_flash_next.tests.test_decode_matmul_sweep import TRACE_REGION_BYTES, _traced_us
from models.demos.qwen38_flash_next.tests.test_galaxy_moe_decode_latency import replay_ms
from models.demos.qwen38_flash_next.tt.fused import expert_mask
from models.demos.qwen38_flash_next.tt.matmul_configs import (
    DECODE_CONFIGS,
    DECODE_MATMULS,
    check,
    compute_config,
    mcast_1d_config,
)
from models.demos.qwen38_flash_next.tt.moe import (
    MoEConfig,
    Qwen38MoE,
    split_experts,
    verify_down_config,
    verify_gate_config,
)

MODEL_MOE_LAYERS = 48
# The masks one trace is replayed on, in order: two disjoint halves of a chip's experts, none and all of them, so that
# every replay follows a different mask and each pattern comes back after the others.
MASK_REPLAYS = ("first", "second", "none", "all", "none", "first", "all", "second", "first")
TOP_K = 10
ACTIVE_COUNTS = (16, 12, 10, 9, 8, 4, 1)
VERIFY_COUNTS = (16, 14, 12, 10, 8)
RESULTS_DIR = Path("generated/qwen38_active_experts")
MIN_PCC_TO_REFERENCE = 0.97  # three bfloat4_b matmuls in a row against fp32
MOE_MIN_PCC_TO_DENSE = 0.9999  # the same kernels on the same weights
L1 = ttnn.L1_MEMORY_CONFIG
GALAXY_PARAMS = {
    "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "l1_small_size": GDN_CONV1D_L1_SMALL_SIZE,
    "trace_region_size": TRACE_REGION_BYTES,
}


def _serving_moe_config(cfg, **overrides):
    """The serving decode MoE: multicore router, fused shared expert, decode L1 / glue / matmul configs, bfp4."""
    return MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        multicore_router=True,
        fused_shared_expert=True,
        decode_l1=True,
        decode_glue=True,
        decode_matmul_configs=True,
        expert_dtype=ttnn.bfloat4_b,
        expert_down_dtype=ttnn.bfloat4_b,
        **overrides,
    )


def metadata_ids(n_devices, experts_per_device, rows, slots):
    """Dispatch metadata [devices, 1, rows, TOP_K] (int32) whose ids select exactly the local slots `slots` on every
    chip: chip d's experts are d * experts_per_device + slot."""
    local = torch.tensor([slots[i % len(slots)] for i in range(rows * TOP_K)]).reshape(1, 1, rows, TOP_K)
    return (torch.arange(n_devices).reshape(-1, 1, 1, 1) * experts_per_device + local).to(torch.int32)


one_chip_and_galaxy = pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (1, 1),
            {"trace_region_size": TRACE_REGION_BYTES},
            id="1x1",
            marks=pytest.mark.skipif(_num_devices() < 1, reason="needs a Blackhole chip"),
        ),
        pytest.param(
            GALAXY_MESH,
            GALAXY_PARAMS,
            id="8x4",
            marks=pytest.mark.skipif(_num_devices() < 32, reason="needs a 32-chip Blackhole Galaxy"),
        ),
    ],
    indirect=True,
)


@torch.no_grad()
@one_chip_and_galaxy
def test_active_expert_matmuls(mesh_device):
    mesh = "x".join(str(d) for d in mesh_device.shape)
    nd = mesh_device.get_num_devices()
    full_gate, full_down = DECODE_MATMULS["routed_gate_bfp4"], DECODE_MATMULS["routed_down_bfp4"]
    epd, inter, hidden, m = full_down.batch, full_down.k, full_gate.k, full_gate.m
    gate_config = mcast_1d_config(full_gate, *DECODE_CONFIGS["routed_gate_bfp4"])
    down_config = mcast_1d_config(full_down, *DECODE_CONFIGS["routed_down_bfp4"])
    grid = mesh_device.compute_with_storage_grid_size()
    assert not check(full_gate, gate_config, grid) and not check(full_down, down_config, grid)

    torch.manual_seed(0)
    x = torch.randn(1, 1, m, hidden).to(torch.bfloat16)
    w_gate, w_up = (torch.randn(1, 1, hidden, epd * inter) * hidden**-0.5 for _ in range(2))
    w_down = torch.randn(1, epd, inter, hidden) * inter**-0.5
    act_ref = torch.nn.functional.silu(x.float() @ w_gate) * (x.float() @ w_up)
    out_ref = act_ref.reshape(1, m, epd, inter).transpose(1, 2) @ w_down  # [1, epd, m, H]

    replicate = ttnn.ReplicateTensorToMesh(mesh_device)

    def put(t, dtype, memory_config, layout=ttnn.TILE_LAYOUT, mapper=replicate):
        return ttnn.from_torch(
            t.contiguous(),
            device=mesh_device,
            dtype=dtype,
            layout=layout,
            memory_config=memory_config,
            mesh_mapper=mapper,
        )

    def chips(t):
        """t [1, epd, m, H] per chip -> [chips, epd, m, H], row-major chip order."""
        return torch.stack([ttnn.to_torch(d).float().reshape(epd, m, hidden) for d in ttnn.get_device_tensors(t)])

    x_tt = put(x, ttnn.bfloat16, L1)
    g_tt = put(w_gate, full_gate.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    u_tt = put(w_up, full_gate.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    d_tt = put(w_down, full_down.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    base = expert_mask.local_expert_base(mesh_device, epd)

    def matmul(case_mm, config, x, w, mask, group_tiles):
        """With a mask: only the groups it marks; without: the dense matmul on the same program."""
        if mask is None:
            return ttnn.matmul(
                x, w, program_config=config, compute_kernel_config=compute_config(case_mm), memory_config=L1
            )
        return ttnn.matmul_active_groups(
            x,
            w,
            mask,
            active_group_tiles=group_tiles,
            program_config=config,
            compute_kernel_config=compute_config(case_mm),
            memory_config=L1,
        )

    gate_matmul = lambda mask: matmul(full_gate, gate_config, x_tt, g_tt, mask, inter // 32)

    def experts(mask):
        """The routed path's expert ops as tt/moe.py runs them at decode (decode_l1, decode_glue): gate, up,
        SiLU(gate) * up, the per-expert view, down; the three matmuls with the mask, or dense without one."""
        gate = gate_matmul(mask)
        up = matmul(full_gate, gate_config, x_tt, u_tt, mask, inter // 32)
        act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=L1)
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        per_expert, act = split_experts(act, epd, inter, L1, as_view=True)
        out = matmul(full_down, down_config, per_expert, d_tt, mask, hidden // 32)
        ttnn.deallocate(act)
        return out

    def chain(metadata):
        mask = expert_mask.active_mask(metadata, base, epd)
        out = experts(mask)
        ttnn.deallocate(mask)
        return out

    out = experts(None)
    dense_out = chips(out)
    ttnn.deallocate(out)
    dense_us = _traced_us(mesh_device, lambda: experts(None))

    act_tt = put(act_ref.reshape(1, m, epd, inter).transpose(1, 2).to(torch.bfloat16), ttnn.bfloat16, L1)
    picker = torch.Generator().manual_seed(144)
    records, wrong = [], []
    for count in ACTIVE_COUNTS:
        slots = sorted(torch.randperm(epd, generator=picker)[:count].tolist())
        ids = metadata_ids(nd, epd, m, slots)
        metadata = put(
            ids,
            ttnn.uint16,
            ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )
        mask = expert_mask.active_mask(metadata, base, epd)
        masks = [ttnn.to_torch(t).flatten().to(torch.int64).tolist() for t in ttnn.get_device_tensors(mask)]
        expected = [expert_mask.mask_reference(ids[d, 0].tolist(), d * epd, epd) for d in range(nd)]
        assert masks == expected, f"{count} selected: the mask differs from its reference on a chip"
        assert all([e for e, f in enumerate(flags) if f] == slots for flags in masks)

        out = chain(metadata)
        got = chips(out)[:, slots]
        ttnn.deallocate(out)
        identical = bool(torch.equal(got, dense_out[:, slots]))
        to_dense = min(pcc(got[d], dense_out[d, slots]) for d in range(nd))
        to_ref = min(pcc(got[d], out_ref[0, slots]) for d in range(nd))
        if not identical or to_ref < MIN_PCC_TO_REFERENCE:
            wrong.append((count, slots, identical, to_dense, to_ref))
        record = {
            "active": count,
            "slots": slots,
            "identical_to_dense": identical,
            "pcc_to_dense": to_dense,
            "pcc": to_ref,
            "mask_us": _traced_us(mesh_device, lambda: expert_mask.active_mask(metadata, base, epd)),
            "gate_us": _traced_us(mesh_device, lambda: gate_matmul(mask)),
            "down_us": _traced_us(
                mesh_device,
                lambda: matmul(full_down, down_config, act_tt, d_tt, mask, hidden // 32),
            ),
            "experts_us": _traced_us(mesh_device, lambda: chain(metadata)),
            "dense_us": dense_us,
        }
        ttnn.deallocate(mask)
        ttnn.deallocate(metadata)
        record["saved_us"] = dense_us - record["experts_us"]
        record["saved_ms_per_step"] = record["saved_us"] * MODEL_MOE_LAYERS / 1e3
        records.append(record)
        print(
            f"ACTIVE_MATMULS mesh={mesh} active={count} mask_us={record['mask_us']:.1f} "
            f"gate_us={record['gate_us']:.1f} down_us={record['down_us']:.1f} "
            f"experts_us={record['experts_us']:.1f} dense_us={dense_us:.1f} saved_us={record['saved_us']:.1f} "
            f"saved_ms_per_step={record['saved_ms_per_step']:.2f} identical_to_dense={identical} "
            f"pcc_to_dense={to_dense:.6f} pcc={to_ref:.4f}",
            flush=True,
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"mesh": mesh, "m": m, "layers": MODEL_MOE_LAYERS, "dense_us": dense_us, "cases": records}
    (RESULTS_DIR / f"matmuls_{mesh}.json").write_text(json.dumps(result, indent=2))
    assert (
        not wrong
    ), f"wrong outputs (selected, slots, identical to dense, PCC to dense, PCC to the reference): {wrong}"


@torch.no_grad()
@one_chip_and_galaxy
def test_active_expert_matmuls_replay_alternating_masks(mesh_device):
    """One trace of the mask program and the gate / up / down matmuls (decode shapes, tuned programs, random bfp4
    weights), replayed on the dispatch metadata of MASK_REPLAYS: the mask and the experts read change between replays
    of the same programs. After every replay the mask must equal its host reference and the selected experts' outputs
    must be bit-identical to the dense path's, whatever the previous replays selected. Fixed seeds and a fixed order:
    the same checks on every run."""
    mesh = "x".join(str(d) for d in mesh_device.shape)
    nd = mesh_device.get_num_devices()
    full_gate, full_down = DECODE_MATMULS["routed_gate_bfp4"], DECODE_MATMULS["routed_down_bfp4"]
    epd, inter, hidden, m = full_down.batch, full_down.k, full_gate.k, full_gate.m
    gate_config = mcast_1d_config(full_gate, *DECODE_CONFIGS["routed_gate_bfp4"])
    down_config = mcast_1d_config(full_down, *DECODE_CONFIGS["routed_down_bfp4"])
    gate_compute, down_compute = compute_config(full_gate), compute_config(full_down)

    torch.manual_seed(0)
    x = torch.randn(1, 1, m, hidden).to(torch.bfloat16)
    w_gate, w_up = (torch.randn(1, 1, hidden, epd * inter) * hidden**-0.5 for _ in range(2))
    w_down = torch.randn(1, epd, inter, hidden) * inter**-0.5
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)

    def put(t, dtype, memory_config):
        return ttnn.from_torch(
            t.contiguous(),
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=memory_config,
            mesh_mapper=replicate,
        )

    x_tt = put(x, ttnn.bfloat16, L1)
    g_tt = put(w_gate, full_gate.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    u_tt = put(w_up, full_gate.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    d_tt = put(w_down, full_down.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    base = expert_mask.local_expert_base(mesh_device, epd)

    def matmul(a, w, config, compute, mask, group_tiles):
        if mask is None:
            return ttnn.matmul(a, w, program_config=config, compute_kernel_config=compute, memory_config=L1)
        return ttnn.matmul_active_groups(
            a,
            w,
            mask,
            active_group_tiles=group_tiles,
            program_config=config,
            compute_kernel_config=compute,
            memory_config=L1,
        )

    def experts(mask):
        gate = matmul(x_tt, g_tt, gate_config, gate_compute, mask, inter // 32)
        up = matmul(x_tt, u_tt, gate_config, gate_compute, mask, inter // 32)
        act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=L1)
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        per_expert, act = split_experts(act, epd, inter, L1, as_view=True)
        out = matmul(per_expert, d_tt, down_config, down_compute, mask, hidden // 32)
        ttnn.deallocate(act)
        return out

    def chips(t):
        return torch.stack([ttnn.to_torch(d).float().reshape(epd, m, hidden) for d in ttnn.get_device_tensors(t)])

    out = experts(None)
    dense_out = chips(out)
    ttnn.deallocate(out)

    order = torch.randperm(epd, generator=torch.Generator().manual_seed(144)).tolist()
    slots = {
        "first": sorted(order[: epd // 2]),
        "second": sorted(order[epd // 2 :]),
        "none": [],
        "all": list(range(epd)),
    }
    assert not set(slots["first"]) & set(slots["second"])
    ids = {name: metadata_ids(nd, epd, m, s) for name, s in slots.items() if s}
    ids["none"] = ids["all"] + epd  # every chip holds only ids of the next chip's experts
    shard = ttnn.ShardTensorToMesh(mesh_device, dim=0)
    hosts = {
        name: ttnn.from_torch(t.contiguous(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=shard)
        for name, t in ids.items()
    }
    expected = {
        name: [expert_mask.mask_reference(t[d, 0].tolist(), d * epd, epd) for d in range(nd)] for name, t in ids.items()
    }
    assert all(not any(flags) for flags in expected["none"])

    metadata = ttnn.to_device(hosts[MASK_REPLAYS[0]], mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # A capture cannot load new programs: run the masked chain once before it.
    mask = expert_mask.active_mask(metadata, base, epd)
    ttnn.deallocate(experts(mask))
    ttnn.deallocate(mask)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        mask = expert_mask.active_mask(metadata, base, epd)
        traced = experts(mask)
    finally:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    wrong = []
    try:
        for replay, name in enumerate(MASK_REPLAYS):
            ttnn.copy_host_to_device_tensor(hosts[name], metadata)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            masks = [ttnn.to_torch(t).flatten().to(torch.int64).tolist() for t in ttnn.get_device_tensors(mask)]
            got = chips(traced)[:, slots[name]]
            mask_ok = masks == expected[name]
            identical = bool(torch.equal(got, dense_out[:, slots[name]]))
            if not mask_ok or not identical:
                wrong.append((replay, name, mask_ok, identical))
            print(
                f"ACTIVE_REPLAY mesh={mesh} replay={replay} mask={name} selected={len(slots[name])} "
                f"mask_ok={mask_ok} identical_to_dense={identical}",
                flush=True,
            )
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    assert not wrong, f"wrong replays (replay, mask, mask as its reference, outputs identical to dense): {wrong}"


@torch.no_grad()
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            GALAXY_MESH,
            GALAXY_PARAMS,
            id="8x4",
            marks=pytest.mark.skipif(_num_devices() < 32, reason="needs a 32-chip Blackhole Galaxy"),
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize("m", [64, 96, 128])
def test_active_expert_matmuls_verify_rows(mesh_device, m):
    """The expert chain at a verify step's m dispatched rows, three ways: gate / up on the default program (the path
    before verify_gate_config; down on verify_down_config in all three), on the 1D gate program the mask needs
    (verify_gate_config) without a mask, and with the mask for VERIFY_COUNTS selected experts. The masked outputs of the selected experts must be
    bit-identical to the unmasked 1D chain's; the 1D chain is compared with the dense path's. Prints ACTIVE_VERIFY
    lines with the traced time per call."""
    nd = mesh_device.get_num_devices()
    grid = mesh_device.compute_with_storage_grid_size()
    full_gate, full_down = DECODE_MATMULS["routed_gate_bfp4"], DECODE_MATMULS["routed_down_bfp4"]
    epd, inter, hidden = full_down.batch, full_down.k, full_gate.k
    gate_config = verify_gate_config(m, hidden, epd * inter, full_gate.weight_dtype, grid)
    down_config = verify_down_config(m, inter, hidden, epd, grid, full_down.weight_dtype)
    assert gate_config is not None and down_config is not None

    torch.manual_seed(0)
    x = torch.randn(1, 1, m, hidden).to(torch.bfloat16)
    w_gate, w_up = (torch.randn(1, 1, hidden, epd * inter) * hidden**-0.5 for _ in range(2))
    w_down = torch.randn(1, epd, inter, hidden) * inter**-0.5
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)

    def put(t, dtype, memory_config, layout=ttnn.TILE_LAYOUT, mapper=replicate):
        return ttnn.from_torch(
            t.contiguous(),
            device=mesh_device,
            dtype=dtype,
            layout=layout,
            memory_config=memory_config,
            mesh_mapper=mapper,
        )

    def chips(t):
        return torch.stack([ttnn.to_torch(d).float().reshape(epd, m, hidden) for d in ttnn.get_device_tensors(t)])

    x_tt = put(x, ttnn.bfloat16, L1)
    g_tt = put(w_gate, full_gate.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    u_tt = put(w_up, full_gate.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    d_tt = put(w_down, full_down.weight_dtype, ttnn.DRAM_MEMORY_CONFIG)
    base = expert_mask.local_expert_base(mesh_device, epd)
    gate_compute, down_compute = compute_config(full_gate), compute_config(full_down)

    def matmul(a, w, config, compute, mask, group_tiles):
        if mask is None:
            return ttnn.matmul(a, w, program_config=config, compute_kernel_config=compute, memory_config=L1)
        return ttnn.matmul_active_groups(
            a,
            w,
            mask,
            active_group_tiles=group_tiles,
            program_config=config,
            compute_kernel_config=compute,
            memory_config=L1,
        )

    def experts(gate_program, mask=None):
        gate = matmul(x_tt, g_tt, gate_program, gate_compute, mask, inter // 32)
        up = matmul(x_tt, u_tt, gate_program, gate_compute, mask, inter // 32)
        act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=L1)
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        per_expert, act = split_experts(act, epd, inter, L1, as_view=True)
        out = matmul(per_expert, d_tt, down_config, down_compute, mask, hidden // 32)
        ttnn.deallocate(act)
        return out

    def host(call):
        out = call()
        got = chips(out)
        ttnn.deallocate(out)
        return got

    dense_out, one_d_out = host(lambda: experts(None)), host(lambda: experts(gate_config))
    one_d_pcc = min(pcc(one_d_out[d], dense_out[d]) for d in range(nd))
    dense_us = _traced_us(mesh_device, lambda: experts(None))
    one_d_us = _traced_us(mesh_device, lambda: experts(gate_config))
    gate_dense_us = _traced_us(mesh_device, lambda: matmul(x_tt, g_tt, None, gate_compute, None, 0))
    gate_one_d_us = _traced_us(mesh_device, lambda: matmul(x_tt, g_tt, gate_config, gate_compute, None, 0))
    print(
        f"ACTIVE_VERIFY m={m} dense_us={dense_us:.1f} one_d_us={one_d_us:.1f} gate_default_us={gate_dense_us:.1f} "
        f"gate_one_d_us={gate_one_d_us:.1f} one_d_identical_to_dense={bool(torch.equal(one_d_out, dense_out))} "
        f"one_d_pcc_to_dense={one_d_pcc:.6f}",
        flush=True,
    )

    def chain(metadata):
        mask = expert_mask.active_mask(metadata, base, epd)
        out = experts(gate_config, mask)
        ttnn.deallocate(mask)
        return out

    picker = torch.Generator().manual_seed(144 + m)
    wrong = []
    for count in VERIFY_COUNTS:
        slots = sorted(torch.randperm(epd, generator=picker)[:count].tolist())
        ids = metadata_ids(nd, epd, m, slots)
        metadata = put(
            ids,
            ttnn.uint16,
            ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )
        mask = expert_mask.active_mask(metadata, base, epd)
        masks = [ttnn.to_torch(t).flatten().to(torch.int64).tolist() for t in ttnn.get_device_tensors(mask)]
        ttnn.deallocate(mask)
        expected = [expert_mask.mask_reference(ids[d, 0].tolist(), d * epd, epd) for d in range(nd)]
        assert masks == expected, f"m={m}, {count} selected: the mask differs from its reference on a chip"
        got = host(lambda: chain(metadata))[:, slots]
        identical = bool(torch.equal(got, one_d_out[:, slots]))
        to_dense = min(pcc(got[d], dense_out[d, slots]) for d in range(nd))
        if not identical or to_dense < MOE_MIN_PCC_TO_DENSE:
            wrong.append((count, slots, identical, to_dense))
        us = _traced_us(mesh_device, lambda: chain(metadata))
        ttnn.deallocate(metadata)
        print(
            f"ACTIVE_VERIFY m={m} active={count} experts_us={us:.1f} dense_us={dense_us:.1f} "
            f"saved_us={dense_us - us:.1f} saved_ms_per_step={(dense_us - us) * MODEL_MOE_LAYERS / 1e3:.2f} "
            f"identical_to_one_d={identical} pcc_to_dense={to_dense:.6f}",
            flush=True,
        )
    assert one_d_pcc >= MOE_MIN_PCC_TO_DENSE, f"the 1D gate program vs the default program: PCC {one_d_pcc:.6f}"
    assert not wrong, f"wrong outputs (selected, slots, identical to the unmasked chain, PCC to dense): {wrong}"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("k", [0, 1, 3], ids=["decode", "verify_k1", "verify_k3"])
def test_active_experts_moe_in_trace(mesh_device, k):
    """The serving MoE (bfp4 experts) with active_experts against the dense path at a decode step's 4 tokens per row
    (k = 0) and a width-k verify step's 4 (k + 1): eager, and in a trace replayed on new inputs (other experts
    selected) against the dense path's eager outputs for those inputs. Then the traced time per call of both (random
    weights route uniformly, so at verify rows more experts are selected here than with the checkpoint)."""
    rows, cols = mesh_device.shape
    tokens, inputs = cols * (k + 1), 4
    cfg = ref.text_config()
    hf_moe = ref.moe(cfg)
    dense_cfg = _serving_moe_config(cfg)
    dense = Qwen38MoE(mesh_device, dense_cfg, ref.state_dict(hf_moe))
    active = Qwen38MoE(mesh_device, dataclasses.replace(dense_cfg, active_experts=True), ref.state_dict(hf_moe))

    g = torch.Generator().manual_seed(144)
    xs = [torch.randn(rows, 1, tokens, cfg.hidden_size, generator=g).to(torch.bfloat16) for _ in range(inputs)]
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None))
    hosts = [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper) for x in xs]
    x_tt = ttnn.to_device(hosts[0], mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def worst(a, b):
        return min(pcc(a[r, c], b[r, c]) for r in range(rows) for c in range(cols))

    # The dense path's outputs for every input, before any capture.
    expected = []
    for host in hosts:
        ttnn.copy_host_to_device_tensor(host, x_tt)
        out = dense.forward(x_tt)
        expected.append(per_device(mesh_device, out))
        ttnn.deallocate(out)
    assert not torch.equal(expected[0], expected[1])

    def run_eager():
        out = active.forward(x_tt)
        got = per_device(mesh_device, out)
        ttnn.deallocate(out)
        return got

    ttnn.copy_host_to_device_tensor(hosts[0], x_tt)
    eager = run_eager()
    eager_again = run_eager()
    eager_pcc = worst(eager, expected[0])
    eager_repeat_diff = (eager - eager_again).abs().max().item()

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = active.forward(x_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    replay_pcc, replay_diff, finite = [], None, True
    try:
        for i in (0, 1, 2, 3, 1, 0):  # back to earlier inputs too: nothing of a previous replay may leak
            ttnn.copy_host_to_device_tensor(hosts[i], x_tt)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            got = per_device(mesh_device, traced)
            finite = finite and bool(torch.isfinite(got).all())
            replay_pcc.append(worst(got, expected[i]))
            if i == 0 and replay_diff is None:
                replay_diff = (got - eager).abs().max().item()
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(traced)
    ttnn.copy_host_to_device_tensor(hosts[0], x_tt)
    active_ms, dense_ms = (replay_ms(mesh_device, lambda moe=moe: moe.forward(x_tt)) for moe in (active, dense))
    print(
        f"ACTIVE_MOE k={k} dispatched_rows={tokens * rows} ms per call: active {active_ms:.4f} dense {dense_ms:.4f} "
        f"({(dense_ms - active_ms) * MODEL_MOE_LAYERS:+.2f} ms per {MODEL_MOE_LAYERS} layers)",
        flush=True,
    )
    print(
        f"ACTIVE_MOE k={k} eager vs the dense path worst PCC {eager_pcc:.6f}; two eager calls max abs diff "
        f"{eager_repeat_diff:.3g}; replay vs eager on the capture's input max abs diff {replay_diff:.3g}; "
        f"replays on inputs 0 1 2 3 1 0 vs the dense path: {' '.join(f'{p:.6f}' for p in replay_pcc)}",
        flush=True,
    )
    assert finite, "non-finite output in a replay"
    assert eager_pcc >= MOE_MIN_PCC_TO_DENSE, f"MoE with active_experts vs the dense path: {eager_pcc:.6f}"
    assert min(replay_pcc) >= MOE_MIN_PCC_TO_DENSE, f"trace replays vs the dense path: {replay_pcc}"
    assert eager_repeat_diff == 0, "two eager calls on one input differ"
    assert replay_diff == 0, "the replay on the capture's input differs from the eager call"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
def test_active_mask_on_dispatched_tokens(mesh_device):
    """Inside the decode MoE: the mask every chip computes against the host reference on the dispatch metadata that
    chip holds, and the chip's expert base. Prints the selected experts per chip."""
    rows, cols = mesh_device.shape
    nd = rows * cols
    cfg = ref.text_config()
    epd, k = cfg.num_experts // nd, cfg.num_experts_per_tok
    moe = Qwen38MoE(mesh_device, _serving_moe_config(cfg, active_experts=True), ref.state_dict(ref.moe(cfg)))
    x = torch.randn(rows, 1, cols, cfg.hidden_size, generator=torch.Generator().manual_seed(144)).to(torch.bfloat16)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None))
    x_tt = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)

    chips = lambda t: [ttnn.to_torch(d).to(torch.int64) for d in ttnn.get_device_tensors(t)]
    seen = {}
    active_mask = expert_mask.active_mask

    def spy(metadata, base, experts, *args, **kwargs):
        mask = active_mask(metadata, base, experts, *args, **kwargs)
        seen.update(metadata=chips(metadata), base=chips(base), mask=chips(mask), spec=f"{list(metadata.shape)}")
        return mask

    expert_mask.active_mask = spy
    try:
        ttnn.deallocate(moe.forward(x_tt))
    finally:
        expert_mask.active_mask = active_mask
    assert seen, "the MoE did not compute the expert mask"

    print(f"ACTIVE_DISPATCH metadata {seen['spec']}", flush=True)
    wrong = []
    for d in range(nd):
        ids = seen["metadata"][d].reshape(-1, k).tolist()
        base = int(seen["base"][d].flatten()[0])
        mask = seen["mask"][d].flatten().tolist()
        selected = [e for e, f in enumerate(mask) if f]
        if base != d * epd or mask != expert_mask.mask_reference(ids, d * epd, epd):
            wrong.append(d)
        print(f"ACTIVE_DISPATCH chip={d} base={base} selected={len(selected)} {selected}", flush=True)
    assert not wrong, f"chips with a wrong expert base or mask: {wrong}"
