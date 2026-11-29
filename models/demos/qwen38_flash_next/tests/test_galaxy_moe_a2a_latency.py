# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device latency of the MoE all_to_all dispatch / combine at the one-user-per-chip decode, on the Galaxy (8, 4).

Flash-Next dims, 512 experts, random weights, the tensors and arguments of Qwen38MoE._routed_partial. Each mesh row
holds its 4 users side by side, one token each (a slot decode step), or 32 tokens per row for comparison. Each target
is captured in a trace and replayed: WARMUP_REPLAYS, then REPLAYS back to back and one synchronize, median over
REPEATS of the time per replay, so the host does not dispatch per op (as in the traced decode).

  dispatch          all_to_all_dispatch of the row's tokens (x and expert ids row-major, as _routed_partial passes them)
  combine-untilize  all_to_all_combine_untilize of the tiled expert outputs (hit blocks only)
  combine           all_to_all_combine (fast metadata scan) of the untilized expert outputs
  routed            Qwen38MoE._routed_partial: dispatch, experts, combine and the layout conversions around them
  moe               Qwen38MoE.forward: router, routed experts, shared expert, add, TP all-reduce

routed and moe also run with the decode MoE switches (MoEConfig.decode_l1 / decode_glue: QWEN38_MOE_DECODE_L1 /
QWEN38_MOE_DECODE_GLUE): base (both off, the other targets' path), l1, glue and l1-glue.

The kernels are JIT-built from the tree the test runs in (its working directory), so running the same file from two
checkouts compares their kernels:

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -s | grep MOE_A2A_LATENCY

"""

import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.perf import instrument
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tt.fused import moe_ksum
from models.demos.qwen38_flash_next.tt.moe import (
    EXPERT_WEIGHTS,
    MoEConfig,
    Qwen38MoE,
    down_program_config,
    split_experts,
    weight_selector_constants,
    weighted_sum_eltwise,
    weighted_sum_over_k,
)

# One user per chip: a mesh row's users side by side, one decode token each.
SLOT_DECODE_TOKENS_PER_ROW = GALAXY_MESH[1]
TRACE_REGION_BYTES = 64 << 20
WARMUP_REPLAYS = 10
REPLAYS = 100
REPEATS = 5


def _free(out):
    for t in out if isinstance(out, (tuple, list)) else (out,):
        ttnn.deallocate(t)


def replay_ms(mesh_device, call):
    """Median device time per replay (ms) of call() captured in a trace."""
    _free(call())  # compiles every program
    ttnn.synchronize_device(mesh_device)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = call()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for _ in range(WARMUP_REPLAYS):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        samples = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            samples.append((time.perf_counter() - t0) * 1e3 / REPLAYS)
        return statistics.median(samples)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        _free(out)


def _dispatch_inputs(moe, x, indices):
    """x and the expert ids row-major, as Qwen38MoE._routed_partial hands them to all_to_all_dispatch."""
    n, k = x.shape[-2], moe.cfg.top_k
    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    idx_rm = ttnn.to_layout(ttnn.reshape(indices, (1, 1, n, k)), ttnn.ROW_MAJOR_LAYOUT)
    if idx_rm.dtype != ttnn.uint16:
        idx_u16 = ttnn.typecast(idx_rm, ttnn.uint16)
        ttnn.deallocate(idx_rm)
        idx_rm = idx_u16
    return x_rm, idx_rm


def _dispatch(moe, x_rm, idx_rm):
    return ttnn.all_to_all_dispatch(
        x_rm,
        idx_rm,
        moe.mapping,
        cluster_axis=moe.cfg.ep_axis,
        output_concat_dim=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _combine(moe, out, metadata):
    return ttnn.all_to_all_combine(
        out,
        metadata,
        moe.mapping,
        cluster_axis=moe.cfg.ep_axis,
        output_shard_dim=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        fast_metadata_scan=True,
    )


DECODE_PATHS = {"base": (False, False), "l1": (True, False), "glue": (False, True), "l1-glue": (True, True)}
CASES = [
    pytest.param(target, path, id=f"{target}-{path}")
    for target in ("dispatch", "combine-untilize", "combine", "routed", "moe")
    for path in (DECODE_PATHS if target in ("routed", "moe") else ("base",))
]


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("tokens_per_row", [SLOT_DECODE_TOKENS_PER_ROW, 32], ids=["slot-decode", "32-per-row"])
@pytest.mark.parametrize("target, decode_path", CASES)
def test_moe_a2a_latency(mesh_device, target, decode_path, tokens_per_row):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    decode_l1, decode_glue = DECODE_PATHS[decode_path]
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        decode_l1=decode_l1,
        decode_glue=decode_glue,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    assert not moe.uses_sparse_experts(tokens_per_row), "decode-sized calls run the dense routed path"
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens_per_row, cfg.hidden_size).to(torch.bfloat16))
    indices, weights = moe.route(x)
    x_rm, idx_rm = _dispatch_inputs(moe, x, indices)
    keep = [x, indices, weights, x_rm, idx_rm]

    if target == "dispatch":
        call = lambda: _dispatch(moe, x_rm, idx_rm)
    elif target in ("combine-untilize", "combine"):
        # The combine side's inputs: the metadata of one dispatch, and tiled expert outputs [experts per device, 1,
        # dispatched rows, H] (random: the combine moves rows, it does not look at their values).
        dispatched, metadata = _dispatch(moe, x_rm, idx_rm)
        ttnn.deallocate(dispatched)
        m = tokens_per_row * moe.ep_size
        out_tiled = ttnn.from_torch(
            torch.randn(moe.experts_per_device, 1, m, cfg.hidden_size).to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        keep += [metadata, out_tiled]
        if target == "combine-untilize":
            call = lambda: ttnn.all_to_all_combine_untilize(out_tiled, metadata, moe.mapping)
        else:
            out_rm = ttnn.all_to_all_combine_untilize(out_tiled, metadata, moe.mapping)
            keep.append(out_rm)
            call = lambda: _combine(moe, out_rm, metadata)
    elif target == "routed":
        call = lambda: moe._routed_partial(x, indices, weights)
    else:
        call = lambda: moe.forward(x)

    ms = replay_ms(mesh_device, call)
    print(
        f"MOE_A2A_LATENCY target={target} path={decode_path} tokens_per_row={tokens_per_row} us_per_call={ms * 1e3:.1f} "
        f"ms_per_48_layers={ms * 48:.2f}",
        flush=True,
    )
    _free(keep)


# all_to_all_dispatch around the reader's switch between reading only the selected mapping rows (tokens x k < 512
# rows) and the whole table: (token, k) pairs per device 40, 320, 480 (just below), 520 (just above) and 1280. Run it
# from main and from this branch: at 520 and 1280 both read the whole table (a control).
# Expert overlap: "random" tokens select mostly different experts; "same" repeats one token across the row, so every
# token selects the same k experts (the most repeated mapping rows).
CROSSOVER_TOKENS_PER_ROW = [4, 32, 48, 52, 128]


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("overlap", ["random", "same"])
@pytest.mark.parametrize("tokens_per_row", CROSSOVER_TOKENS_PER_ROW, ids=lambda n: f"{n}-per-row")
def test_dispatch_crossover(mesh_device, tokens_per_row, overlap):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    tokens_per_row_drawn = tokens_per_row if overlap == "random" else 1
    x = torch.randn(rows, 1, tokens_per_row_drawn, cfg.hidden_size).expand(rows, 1, tokens_per_row, cfg.hidden_size)
    x = to_rows(mesh_device, x.contiguous().to(torch.bfloat16))
    indices, weights = moe.route(x)
    x_rm, idx_rm = _dispatch_inputs(moe, x, indices)
    ms = replay_ms(mesh_device, lambda: _dispatch(moe, x_rm, idx_rm))
    pairs = tokens_per_row * cfg.num_experts_per_tok
    print(
        f"MOE_A2A_LATENCY target=dispatch-crossover overlap={overlap} tokens_per_row={tokens_per_row} pairs={pairs} "
        f"mapping_rows={cfg.num_experts} us_per_call={ms * 1e3:.1f}",
        flush=True,
    )
    _free([x, indices, weights, x_rm, idx_rm])


def _device_ops(call):
    """Names of the device operations call() launches (graph capture; views and reshapes that only relabel a buffer
    launch none)."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        _free(call())
    finally:
        graph = ttnn.graph.end_graph_capture()
    names = [n["params"]["name"] for n in graph if n["node_type"] == "function_start"]
    return [name for name in names if "DeviceOperation" in name]


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("path", ["eltwise", "glue", "fused", "fused-c2", "fused-c4", "fused-c8"])
@pytest.mark.parametrize("tokens_per_row", [1, SLOT_DECODE_TOKENS_PER_ROW, 8, 12, 16, 32], ids=lambda n: f"{n}-per-row")
def test_weighted_sum_latency(mesh_device, tokens_per_row, path):
    """The routed path's weighted sum over k alone: eltwise (tilize, weights to [k, 1, N, 1], mul, sum over k) vs
    decode_glue's (flat tilize, weights x expand, x mask, selector matmul) vs fused (tt/fused/moe_ksum.py, one
    program), on the combine output [k, 1, N, H]
    (ROW_MAJOR) and the routing weights [1, 1, N, k] (TILE), in L1 as decode_l1 keeps them. Per call: traced replay
    time, TT-NN calls from Python and device operations launched."""
    cfg = ref.text_config()
    k, n, hidden = cfg.num_experts_per_tok, tokens_per_row, cfg.hidden_size
    mem = ttnn.L1_MEMORY_CONFIG

    def put(t, layout):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=layout,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    combined = put(torch.randn(k, 1, n, hidden), ttnn.ROW_MAJOR_LAYOUT)
    weights = put(torch.rand(1, 1, n, k), ttnn.TILE_LAYOUT)
    expand, mask = (put(c, ttnn.TILE_LAYOUT) for c in weight_selector_constants(k, n))
    if path == "glue":
        call = lambda: weighted_sum_over_k(combined, weights, expand, mask, mem)
    elif path.startswith("fused"):
        # fused: moe_ksum.COLS_PER_CORE; fused-c<n>: n output columns per core
        cols = int(path.split("-c")[1]) if "-c" in path else None
        call = lambda: moe_ksum.weighted_k_sum(combined, weights, mem, cols_per_core=cols)
    else:
        call = lambda: weighted_sum_eltwise(combined, weights, mem)
    ms = replay_ms(mesh_device, call)
    with instrument.OpCounter() as counter:
        _free(call())
    device_ops = _device_ops(call)
    print(
        f"MOE_A2A_LATENCY target=weighted-sum path={path} tokens_per_row={n} us_per_call={ms * 1e3:.1f} "
        f"ttnn_calls={sum(counter.counts.values())} device_ops={len(device_ops)} ({', '.join(device_ops)})",
        flush=True,
    )
    _free([combined, weights, expand, mask])


# The decode router tail as one program (MoEConfig.fused_router_tail) against the multicore router, on the serving
# decode MoE (fused shared expert, decode L1 / glue, the tuned decode matmul configs), slot decode, traced:
#
#   route  Qwen38MoE.route (router matmul + the selection)
#   moe    Qwen38MoE.forward
#
#   pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -k router_tail_latency -s \
#       | grep MOE_ROUTER_TAIL_LATENCY
@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("router", ["multicore", "fused-tail"])
@pytest.mark.parametrize("target", ["route", "moe"])
def test_router_tail_latency(mesh_device, target, router):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    moe_cfg = MoEConfig(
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
        fused_router_tail=router == "fused-tail",
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    tokens_per_row = SLOT_DECODE_TOKENS_PER_ROW
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens_per_row, cfg.hidden_size).to(torch.bfloat16))
    call = (lambda: moe.route(x)) if target == "route" else (lambda: moe.forward(x))
    ms = replay_ms(mesh_device, call)
    print(
        f"MOE_ROUTER_TAIL_LATENCY target={target} router={router} tokens_per_row={tokens_per_row} "
        f"us_per_call={ms * 1e3:.1f} ms_per_48_layers={ms * 48:.2f}",
        flush=True,
    )
    _free([x])


# Device time of the parts the routed experts' weight format changes, per format (tt/moe.py EXPERT_WEIGHTS)
# and math fidelity (MoEConfig.expert_lofi), with the serving decode switches (decode_l1, decode_glue):
#
#   gate     one gate projection [m, H] x [H, 16 * I] (the 17 Nov reference: 75.6 us at m = 32, bf8_b, HiFi2)
#   experts  gate, up, SiLU-multiply, the expert split and the batched down projection, as _routed_partial runs them
#   routed   Qwen38MoE._routed_partial (dispatch, experts, combine)
#   moe      Qwen38MoE.forward
#
#   pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -k expert_weights -s \
#       | grep MOE_EXPERT_WEIGHTS_LATENCY
EXPERT_WEIGHT_CASES = [
    pytest.param(weights, lofi, id=f"{weights}-{'lofi' if lofi else 'hifi2'}")
    for weights in EXPERT_WEIGHTS
    for lofi in (False, True)
]


def _dense_experts(moe, h, n):
    """The dense routed experts of _routed_partial on h [1, 1, m, H] (TILE) -> the down output [1, epd, m, H]."""
    cfg, epd, m = moe.cfg, moe.experts_per_device, h.shape[-2]
    mem = moe._routed_memory_config(m)
    gate = ttnn.matmul(h, moe.w_gate, compute_kernel_config=moe.expert_compute, memory_config=mem)
    up = ttnn.matmul(h, moe.w_up, compute_kernel_config=moe.expert_compute, memory_config=mem)
    act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=mem)
    ttnn.deallocate(gate)
    ttnn.deallocate(up)
    per_expert, act = split_experts(act, epd, cfg.inter, mem, as_view=cfg.decode_glue and m == ttnn.TILE_SIZE)
    out = ttnn.matmul(
        per_expert,
        moe.w_down,
        program_config=down_program_config(n, m, cfg.inter, cfg.hidden, moe.grid),
        compute_kernel_config=moe.expert_compute,
        memory_config=mem,
    )
    ttnn.deallocate(act)
    return out


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("tokens_per_row", [SLOT_DECODE_TOKENS_PER_ROW, 32], ids=["slot-decode", "32-per-row"])
@pytest.mark.parametrize("weights, lofi", EXPERT_WEIGHT_CASES)
@pytest.mark.parametrize("target", ["gate", "experts", "routed", "moe"])
def test_expert_weights_latency(mesh_device, target, weights, lofi, tokens_per_row):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    gate_up_dtype, down_dtype = EXPERT_WEIGHTS[weights]
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        decode_l1=True,
        decode_glue=True,
        expert_dtype=gate_up_dtype,
        expert_down_dtype=down_dtype,
        expert_lofi=lofi,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens_per_row, cfg.hidden_size).to(torch.bfloat16))
    indices, weights_tt = moe.route(x)
    keep = [x, indices, weights_tt]
    m = tokens_per_row * moe.ep_size
    if target in ("gate", "experts"):
        # The dispatched rows' activations as the experts read them (values do not change the time).
        mem = moe._routed_memory_config(m)
        h = to_rows(mesh_device, torch.randn(rows, 1, m, cfg.hidden_size).to(torch.bfloat16), memory_config=mem)
        keep.append(h)
        if target == "gate":
            call = lambda: ttnn.matmul(h, moe.w_gate, compute_kernel_config=moe.expert_compute, memory_config=mem)
        else:
            call = lambda: _dense_experts(moe, h, tokens_per_row)
    elif target == "routed":
        call = lambda: moe._routed_partial(x, indices, weights_tt)
    else:
        call = lambda: moe.forward(x)

    ms = replay_ms(mesh_device, call)
    print(
        f"MOE_EXPERT_WEIGHTS_LATENCY target={target} weights={weights} fidelity={'lofi' if lofi else 'hifi2'} "
        f"tokens_per_row={tokens_per_row} m={m} us_per_call={ms * 1e3:.1f} ms_per_48_layers={ms * 48:.2f}",
        flush=True,
    )
    _free(keep)


# The routed experts' tuned configs on bfloat4_b weights (tt/matmul_configs.py routed_gate_bfp4 / routed_down_bfp4)
# against the bf8 ones they replace (the default program for gate / up, 8x5 for the down projection): the serving
# decode MoE (multicore router, fused shared expert, decode L1 / glue), slot decode, traced, per layer.
#
#   pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -k bfp4_decode_configs -s \
#       | grep MOE_BFP4_CONFIGS_LATENCY
@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("configs", ["bf8-configs", "bfp4-configs"])
@pytest.mark.parametrize("target", ["routed", "moe"])
def test_bfp4_decode_configs_latency(mesh_device, monkeypatch, target, configs):
    from models.demos.qwen38_flash_next.tt import matmul_configs

    if configs == "bf8-configs":
        monkeypatch.delitem(matmul_configs.DECODE_CONFIGS, "routed_gate_bfp4")
        monkeypatch.delitem(matmul_configs.DECODE_CONFIGS, "routed_down_bfp4")
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    gate_up_dtype, down_dtype = EXPERT_WEIGHTS["bfp4"]
    moe_cfg = MoEConfig(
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
        expert_dtype=gate_up_dtype,
        expert_down_dtype=down_dtype,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    x = to_rows(mesh_device, torch.randn(rows, 1, SLOT_DECODE_TOKENS_PER_ROW, cfg.hidden_size).to(torch.bfloat16))
    indices, weights = moe.route(x)
    call = (lambda: moe._routed_partial(x, indices, weights)) if target == "routed" else (lambda: moe.forward(x))
    ms = replay_ms(mesh_device, call)
    print(
        f"MOE_BFP4_CONFIGS_LATENCY target={target} configs={configs} us_per_call={ms * 1e3:.1f} "
        f"ms_per_48_layers={ms * 48:.2f}",
        flush=True,
    )
    _free([x, indices, weights])


# The fused weighted sum over k (MoEConfig.fused_ksum) on the serving decode MoE (bfp4 experts, multicore router with
# the fused router tail, fused shared expert, decode L1 / glue, tuned decode matmul configs), slot decode, traced, per
# layer, with the fused k-sum off and on (fused-ksum-c<n>: n output columns per core, moe_ksum.COLS_PER_CORE):
#
#   pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -k fused_ksum_moe_latency -s \
#       | grep MOE_FUSED_KSUM_LATENCY
@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize(
    "fused_ksum, cols_per_core",
    [(False, None), (True, None), (True, 2), (True, 4), (True, 8)],
    ids=["glue", "fused-ksum", "fused-ksum-c2", "fused-ksum-c4", "fused-ksum-c8"],
)
@pytest.mark.parametrize("target", ["routed", "moe"])
def test_fused_ksum_moe_latency(mesh_device, monkeypatch, target, fused_ksum, cols_per_core):
    if cols_per_core is not None:
        monkeypatch.setattr(moe_ksum, "COLS_PER_CORE", cols_per_core)
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    gate_up_dtype, down_dtype = EXPERT_WEIGHTS["bfp4"]
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        multicore_router=True,
        expert_dtype=gate_up_dtype,
        expert_down_dtype=down_dtype,
        fused_shared_expert=True,
        decode_l1=True,
        decode_glue=True,
        fused_router_tail=True,
        fused_ksum=fused_ksum,
        decode_matmul_configs=True,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    x = to_rows(mesh_device, torch.randn(rows, 1, SLOT_DECODE_TOKENS_PER_ROW, cfg.hidden_size).to(torch.bfloat16))
    indices, weights = moe.route(x)
    if target == "routed":
        call = lambda: moe._routed_partial(x, indices, weights)
    else:
        call = lambda: moe.forward(x)
    ms = replay_ms(mesh_device, call)
    variant = "glue" if not fused_ksum else f"fused-ksum cols_per_core={moe_ksum.COLS_PER_CORE}"
    print(
        f"MOE_FUSED_KSUM_LATENCY target={target} variant={variant} "
        f"us_per_call={ms * 1e3:.1f} ms_per_48_layers={ms * 48:.2f}",
        flush=True,
    )
    _free([x, indices, weights])


# The fused k-sum taking the router tail's ROW_MAJOR weights (MoEConfig.ksum_rm_weights, QWEN38_MOE_KSUM_RM_WEIGHTS) vs
# the TILE weights (a tilize between the two programs), on the serving decode MoE as test_fused_ksum_moe_latency, the
# same layer and input: Qwen38MoE.forward eagerly with each, every chip's output compared bitwise (asserted), then
# each traced, per layer:
#
#   pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -k ksum_rm_weights -s \
#       | grep MOE_KSUM_RM_WEIGHTS
@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
def test_ksum_rm_weights_moe(mesh_device):
    from dataclasses import replace

    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    gate_up_dtype, down_dtype = EXPERT_WEIGHTS["bfp4"]
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        multicore_router=True,
        expert_dtype=gate_up_dtype,
        expert_down_dtype=down_dtype,
        fused_shared_expert=True,
        decode_l1=True,
        decode_glue=True,
        fused_router_tail=True,
        fused_ksum=True,
        decode_matmul_configs=True,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    x = to_rows(mesh_device, torch.randn(rows, 1, SLOT_DECODE_TOKENS_PER_ROW, cfg.hidden_size).to(torch.bfloat16))
    outputs, ms = {}, {}
    for rm in (False, True):
        moe.cfg = replace(moe_cfg, ksum_rm_weights=rm)
        indices, weights = moe.route(x)
        expected_layout = ttnn.ROW_MAJOR_LAYOUT if rm else ttnn.TILE_LAYOUT
        assert weights.layout == expected_layout, f"ksum_rm_weights={rm}: route() gave {weights.layout} weights"
        _free([indices, weights])
        out = moe.forward(x)
        outputs[rm] = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
        ttnn.deallocate(out)
        ms[rm] = replay_ms(mesh_device, lambda: moe.forward(x))
    same = all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(outputs[False], outputs[True]))
    saved_ms = ms[False] - ms[True]
    for rm in (False, True):
        print(
            f"MOE_KSUM_RM_WEIGHTS target=moe ksum_rm_weights={int(rm)} us_per_call={ms[rm] * 1e3:.1f} "
            f"ms_per_48_layers={ms[rm] * 48:.2f}",
            flush=True,
        )
    print(
        f"MOE_KSUM_RM_WEIGHTS bitwise={same} chips={len(outputs[True])} "
        f"saved_us_per_layer={saved_ms * 1e3:.1f} saved_ms_per_48_layers={saved_ms * 48:.2f}",
        flush=True,
    )
    assert same, "the MoE output with ROW_MAJOR k-sum weights differs from the TILE-weights path"
    _free([x])
