# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device latency (and bitwise check vs plain decode) of one MoE layer at speculative verify shapes, on the Galaxy (8, 4): what each extra verify input
per user costs in the MoE (Task 104).

A verify step of width k gives every user k + 1 rows, so each mesh row's MoE call takes cols * (k + 1) tokens and the
expert-parallel dispatch gathers m = 8 * cols * (k + 1) rows per chip (32 at k = 0, a plain decode step). The decode
tunings assume one tile row (m = 32): intermediates in L1 (decode_l1), the per-expert split as a view (decode_glue);
at k >= 1 the routed path takes DRAM intermediates and 16 slices + a concat. Measured per k, traced (the replay
method of test_galaxy_moe_decode_latency), with the serving defaults (multicore router, fused shared expert, decode
L1 / glue / matmul configs on):

  full-moe   Qwen38MoE.forward: router, routed experts, shared expert, add, TP all-reduce
  router     Qwen38MoE.route
  routed     Qwen38MoE._routed_partial on precomputed routing: dispatch, tilize, expert matmuls, combine, weighted sum
  shared     Qwen38MoE._shared_partial

The routed down projection at k >= 1, two ways (the serving path is `routed`):

  routed                the whole m on the decode step's tuned routed_down 1D program with per_core_M = m / 32
                        (tt/moe.py verify_down_config, the default since 2026-11-26 night)
  routed-whole-default  the whole m on the default matmul program (the path before)

(11-26 night: one tile row at a time on the 32-row program lost to both at k = 2, 3 and to the tuned call at every k:
0.571 / 0.696 / 0.838 vs tuned 0.506 / 0.552 / 0.618 ms per layer; removed.)

The L1 intermediates are kept up to m = 128 in both (tt/moe.py L1_ROUTED_MAX_ROWS, measured 2026-11-26).

Random weights: today's routed path computes all local experts for every dispatched row whatever the routing, so its
cost does not depend on which experts are picked. Prints `MOE_VERIFY_ROWS ...` lines; per extra input over the 48
layers = (ms(k) - ms(0)) / k * 48.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_verify_rows.py -s | grep MOE_VERIFY_ROWS
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tests.test_galaxy_moe_decode_latency import TRACE_REGION_BYTES, replay_ms
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE, verify_down_config

USERS_PER_ROW = GALAXY_MESH[1]
MODEL_MOE_LAYERS = 48
MAX_K = 3


ROUTED_VARIANTS = ("routed-whole-default",)


def _serving_moe(mesh_device):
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
    )
    return cfg, Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("k", list(range(MAX_K + 1)))
@pytest.mark.parametrize("target", ["full-moe", "router", "routed", "routed-whole-default", "shared"])
def test_moe_verify_rows(mesh_device, target, k):
    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    n = USERS_PER_ROW * (k + 1)  # tokens per mesh row (token-major verify rows)
    m = n * moe.ep_size  # rows each chip's experts take after dispatch
    x = to_rows(mesh_device, torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16))
    indices = weights = None
    if target.startswith("routed"):
        indices, weights = moe.route(x)
    if target == "routed-whole-default":  # the path before: no tuned program above one tile row
        serving = moe._down_config
        moe._down_config = lambda act, n_, m_: serving(act, n_, m_) if m_ == ttnn.TILE_SIZE else None
    calls = {
        "full-moe": lambda: moe.forward(x),
        "router": lambda: moe.route(x),
        "shared": lambda: moe._shared_partial(x),
    }
    calls.update({t: (lambda: moe._routed_partial(x, indices, weights)) for t in ("routed", *ROUTED_VARIANTS)})
    ms = replay_ms(mesh_device, calls[target])
    path = "l1" if moe._routed_memory_config(m) == ttnn.L1_MEMORY_CONFIG else "dram"
    tuned = verify_down_config(
        m, cfg.moe_intermediate_size, cfg.hidden_size, moe.experts_per_device, moe.grid, moe.cfg.expert_down_dtype
    )
    down = target.removeprefix("routed-") if target in ROUTED_VARIANTS else ("whole-tuned" if tuned else "decode")
    print(
        f"MOE_VERIFY_ROWS target={target} k={k} tokens_per_row={n} dispatched_rows={m} routed_intermediates={path} "
        f"down={down} "
        f"ms_per_layer={ms:.4f} ms_per_{MODEL_MOE_LAYERS}_layers={ms * MODEL_MOE_LAYERS:.3f}",
        flush=True,
    )
    for t in (x, indices, weights):
        if t is not None:
            ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("k", list(range(1, MAX_K + 1)))
def test_moe_rows_bitwise_vs_plain(mesh_device, k):
    """The same 4 tokens per mesh row through the MoE alone (a plain decode step's shape, m = 32 dispatched rows) and
    as the first rows of a width-k verify call (m = 32 (k + 1)): bitwise equal unless the verify shape runs other
    programs. 75 / 10240 values differ at every k, on the default down program (11-26 morning), one tile row at a
    time on the decode program and the tuned whole-m program (11-26 night) alike: the down projection is not the cause
    (test_moe_rows_bitwise_by_stage splits it by stage). A suspect for speculative outputs leaving plain greedy at
    near-ties. Prints MOE_ROWS_BITWISE; asserts nothing about equality, only that the outputs are close."""
    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    n = USERS_PER_ROW * (k + 1)
    host = torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16)
    big = to_rows(mesh_device, host)
    small = to_rows(mesh_device, host[:, :, :USERS_PER_ROW].contiguous())
    out_big, out_small = moe.forward(big), moe.forward(small)
    a = ttnn.to_torch(ttnn.get_device_tensors(out_big)[0]).float()[..., :USERS_PER_ROW, :]
    b = ttnn.to_torch(ttnn.get_device_tensors(out_small)[0]).float()
    diff = (a - b).abs()
    equal = bool(torch.equal(a, b))
    print(
        f"MOE_ROWS_BITWISE k={k} dispatched_rows={n * moe.ep_size} vs {USERS_PER_ROW * moe.ep_size} bitwise={equal} "
        f"max_abs_diff={diff.max().item():.3e} differing={int((diff > 0).sum())}/{diff.numel()}",
        flush=True,
    )
    assert diff.max().item() <= 0.05 * b.abs().max().item() + 1e-3, "verify-shape MoE rows far from plain decode's"
    for t in (big, small, out_big, out_small):
        ttnn.deallocate(t)


def _chip0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _diff(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return f"bitwise={bool(torch.equal(a, b))} differing={int((d > 0).sum())}/{d.numel()} max={d.max().item():.3e}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("k", [1, 3])
def test_moe_rows_bitwise_by_stage(mesh_device, k):
    """Where the verify-shape MoE leaves the plain step's rounding (test_moe_rows_bitwise_vs_plain: 75 / 10240 values
    differ at every k, before and after the row-tiled down projection): the same 4 tokens per mesh row through each
    stage at the plain shape (4 tokens per row) and as the first rows of a width-k verify call, compared on chip 0.
    Stages: router (indices, weights), the combine output (each token's k expert outputs: dispatch + gate / up + down
    + combine), the routing-weight sum (weighted_sum_over_k), the routed partial, the shared partial, their sum and the
    cross-column all_reduce (forward). Prints MOE_STAGE lines; asserts nothing."""
    from models.demos.qwen38_flash_next.tt import moe as moe_module

    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    u = USERS_PER_ROW
    n = u * (k + 1)
    host = torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16)
    shapes = {"verify": to_rows(mesh_device, host), "plain": to_rows(mesh_device, host[:, :, :u].contiguous())}
    seen = {}
    real_sum = moe_module.weighted_sum_over_k

    def capture(combined, weights, expand, mask, memory_config):
        seen["combined"] = _chip0(combined)  # ROW_MAJOR [k, 1, N, H]
        out = real_sum(combined, weights, expand, mask, memory_config)
        seen["weighted_sum"] = _chip0(out)
        return out

    moe_module.weighted_sum_over_k = capture
    got = {}
    try:
        for name, x in shapes.items():
            seen.clear()
            indices, weights = moe.route(x)
            routed = moe._routed_partial(x, indices, weights)
            shared = moe._shared_partial(x)
            total = ttnn.add(routed, shared, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = moe.forward(x)
            got[name] = {
                "router indices": _chip0(indices)[..., :u, :],
                "router weights": _chip0(weights)[..., :u, :],
                "expert outputs (combine)": seen["combined"][:, :, :u],
                "routing-weight sum": seen["weighted_sum"][..., :u, :],
                "routed partial": _chip0(routed)[..., :u, :],
                "shared partial": _chip0(shared)[..., :u, :],
                "routed + shared": _chip0(total)[..., :u, :],
                "all_reduce (forward)": _chip0(out)[..., :u, :],
            }
            for t in (indices, weights, routed, shared, total, out):
                ttnn.deallocate(t)
    finally:
        moe_module.weighted_sum_over_k = real_sum
    for stage in got["plain"]:
        print(f"MOE_STAGE k={k} stage={stage!r}: {_diff(got['verify'][stage], got['plain'][stage])}", flush=True)
    for x in shapes.values():
        ttnn.deallocate(x)


def _routed_stages(moe, x, indices, weights):
    """The routed path's inputs to each stage at x's shape (as Qwen38MoE._routed_partial, eager) -> (stage calls
    {name: call() -> outputs}, made tensors to free). Each call reruns one stage on its precomputed inputs."""
    from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI2

    cfg, epd = moe.cfg, moe.experts_per_device
    n, k = x.shape[-2], cfg.top_k
    m = n * moe.ep_size
    mem = moe._routed_memory_config(m)
    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
    idx_rm = ttnn.to_layout(ttnn.reshape(indices, (1, 1, n, k)), ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
    if idx_rm.dtype != ttnn.uint16:
        idx_rm = ttnn.typecast(idx_rm, ttnn.uint16, memory_config=mem)

    def dispatch():
        return tuple(  # a list from ttnn; replay_ms frees a tuple
            ttnn.all_to_all_dispatch(
                x_rm,
                idx_rm,
                moe.mapping,
                cluster_axis=cfg.ep_axis,
                output_concat_dim=2,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )

    dispatched, metadata = dispatch()

    def tilize():
        return ttnn.to_layout(ttnn.reshape(dispatched, (1, 1, m, cfg.hidden)), ttnn.TILE_LAYOUT, memory_config=mem)

    h = tilize()

    def gate_up():
        gate = ttnn.matmul(h, moe.w_gate, compute_kernel_config=COMPUTE_HIFI2, memory_config=mem)
        up = ttnn.matmul(h, moe.w_up, compute_kernel_config=COMPUTE_HIFI2, memory_config=mem)
        act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=mem)
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        return act

    act = gate_up()

    by_rows = cfg.decode_glue and m % ttnn.TILE_SIZE == 0 and m // ttnn.TILE_SIZE < epd  # as Qwen38MoE._routed_down
    T = ttnn.TILE_SIZE

    def split():  # split_experts without freeing act (replayed): views of each tile row (+ row slices, concat), else
        # expert column slices + concat
        if by_rows and m == T:
            return ttnn.experimental.view(act, [1, epd, m, cfg.inter])
        if by_rows:
            blocks = [ttnn.slice(act, (0, 0, r * T, 0), (1, 1, (r + 1) * T, act.shape[-1])) for r in range(m // T)]
            views = [ttnn.experimental.view(b, [1, epd, T, cfg.inter]) for b in blocks]
            out = ttnn.concat(views, dim=2, memory_config=mem)
            for b in blocks:
                ttnn.deallocate(b)
            return out
        return split_columns()

    def split_columns():  # the split before 2026-11-27 at verify shapes, timed next to split
        parts = [ttnn.slice(act, (0, 0, 0, j * cfg.inter), (1, 1, m, (j + 1) * cfg.inter)) for j in range(epd)]
        out = ttnn.concat(parts, dim=1, memory_config=mem)
        for t in parts:
            ttnn.deallocate(t)
        return out

    per_expert = split()

    def down():
        return ttnn.matmul(
            per_expert,
            moe.w_down,
            program_config=moe._down_config(per_expert, n, m),
            compute_kernel_config=COMPUTE_HIFI2,
            memory_config=mem,
        )

    out = down()
    out_tiled = ttnn.reshape(out, (epd, 1, m, cfg.hidden))

    def combine():
        untiled = ttnn.all_to_all_combine_untilize(out_tiled, metadata, moe.mapping, memory_config=mem)
        combined = ttnn.all_to_all_combine(
            untiled,
            metadata,
            moe.mapping,
            cluster_axis=cfg.ep_axis,
            output_shard_dim=2,
            memory_config=mem,
            fast_metadata_scan=True,
        )
        ttnn.deallocate(untiled)
        return combined

    combined = combine()
    stages = {"dispatch": dispatch, "tilize": tilize, "gate_up": gate_up, "down": down, "combine": combine}
    is_view = by_rows and m == T  # no op
    if not is_view:
        stages["split"] = split
        stages["split_columns"] = split_columns
    if cfg.decode_glue and n <= ttnn.TILE_SIZE:
        from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI4, flat_slot_rows, weighted_sum_over_k

        expand, mask = moe._weight_selector(n)
        stages["weighted_sum"] = lambda: weighted_sum_over_k(combined, weights, expand, mask, mem)
        # Its parts (timed only, not in the sum): the padded matrix as built now (one tilize_with_val_padding) and as
        # before 2026-11-27 (row-major pad, then tilize), the selector, the matmul.
        k_slots, T = combined.shape[0], ttnn.TILE_SIZE

        def flat_old():
            padded = ttnn.pad(combined, [(0, 0), (0, 0), (0, T - n), (0, 0)], 0.0, memory_config=mem)
            flat = ttnn.to_layout(
                ttnn.reshape(padded, (1, 1, k_slots * T, cfg.hidden)), ttnn.TILE_LAYOUT, memory_config=mem
            )
            ttnn.deallocate(padded)
            return flat

        def selector():
            repeated = ttnn.matmul(weights, expand, compute_kernel_config=COMPUTE_HIFI4, memory_config=mem)
            out = ttnn.mul(repeated, mask, memory_config=mem)
            ttnn.deallocate(repeated)
            return out

        sel_t, flat_t = selector(), flat_slot_rows(combined, mem)
        made_parts = [sel_t, flat_t]
        stages["wsum_part_flat"] = lambda: flat_slot_rows(combined, mem)
        stages["wsum_part_flat_old"] = flat_old
        stages["wsum_part_selector"] = selector
        stages["wsum_part_matmul"] = lambda: ttnn.matmul(
            sel_t, flat_t, compute_kernel_config=COMPUTE_HIFI4, memory_config=mem
        )
        new, old_flat = flat_slot_rows(combined, mem), flat_old()
        same = torch.equal(
            ttnn.to_torch(ttnn.get_device_tensors(new)[0]), ttnn.to_torch(ttnn.get_device_tensors(old_flat)[0])
        )
        print(f"MOE_ROUTED_STAGE n={n} wsum flat new == old bitwise={same}", flush=True)
        assert same, "the one-pass padded matrix differs from the pad + tilize one"
        ttnn.deallocate(new)
        ttnn.deallocate(old_flat)
    made = [x_rm, idx_rm, dispatched, metadata, h, act, out, combined] + ([] if is_view else [per_expert])
    made += locals().get("made_parts", [])
    return stages, made


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("k", list(range(MAX_K + 1)))
def test_moe_routed_stage_costs(mesh_device, k):
    """Traced device time of each stage of the routed path (dispatch, tilize, gate / up + SiLU-mul, down, combine
    untilize + combine, routing-weight sum) at a width-k verify call's rows, each stage replayed alone on its
    precomputed inputs: which stages grow with the verify rows. Prints MOE_ROUTED_STAGE lines."""
    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    n = USERS_PER_ROW * (k + 1)
    x = to_rows(mesh_device, torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16))
    indices, weights = moe.route(x)
    stages, made = _routed_stages(moe, x, indices, weights)
    try:
        total = 0.0
        for name, call in stages.items():
            ms = replay_ms(mesh_device, call)
            parts_only = name == "split_columns" or name.startswith("wsum_part")  # timed for comparison, not summed
            total += 0.0 if parts_only else ms
            print(
                f"MOE_ROUTED_STAGE k={k} dispatched_rows={n * moe.ep_size} stage={name} ms={ms:.4f} "
                f"ms_per_{MODEL_MOE_LAYERS}_layers={ms * MODEL_MOE_LAYERS:.3f}",
                flush=True,
            )
        print(f"MOE_ROUTED_STAGE k={k} stage=sum ms={total:.4f}", flush=True)
    finally:
        for t in made + [x, indices, weights]:
            ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("k", list(range(MAX_K + 1)))
def test_moe_gate_up_verify_configs(mesh_device, k):
    """The routed gate (= up) projection [m, H] x [H, epd * I] at a width-k verify call's m = 32 (k + 1) dispatched
    rows: the default program (today's call at every m) vs the 1D / 2D configs of the decode sweep
    (matmul_configs.sweep_variants, fp32 accumulation on: the model's rounding), input and output in L1 as the model
    runs it. Each variant's output compared bitwise with the default program's at the same m (the verify rows are
    bitwise equal to the plain step's today). Prints MOE_GATE_UP lines."""
    from dataclasses import replace

    from models.demos.qwen38_flash_next.tt.matmul_configs import DECODE_MATMULS, sweep_variants
    from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI2

    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    m = ttnn.TILE_SIZE * (k + 1)
    h = to_rows(mesh_device, torch.randn(rows, 1, m, cfg.hidden_size).to(torch.bfloat16))
    h = ttnn.to_memory_config(h, ttnn.L1_MEMORY_CONFIG)
    mm = replace(DECODE_MATMULS["routed_gate"], m=m)

    def call(config):
        return lambda: ttnn.matmul(
            h,
            moe.w_gate,
            program_config=config,
            compute_kernel_config=COMPUTE_HIFI2,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    reference = _chip0(call(None)())
    variants = [v for v in sweep_variants(mm, moe.grid) if v.fp32_acc and v.config is not None and not v.out_l1]
    results = [("default", replay_ms(mesh_device, call(None)), True)]
    for v in variants:
        try:
            out = call(v.config)()
        except Exception as e:  # a config the program rejects at this shape: reported, not fatal
            print(f"MOE_GATE_UP k={k} m={m} variant={v.name} error={str(e).splitlines()[0][:120]}", flush=True)
            continue
        same = bool(torch.equal(_chip0(out), reference))
        ttnn.deallocate(out)
        results.append((v.name, replay_ms(mesh_device, call(v.config)), same))
    base = results[0][1]
    for name, ms, same in sorted(results, key=lambda r: r[1]):
        print(
            f"MOE_GATE_UP k={k} m={m} variant={name} ms={ms:.4f} vs_default={base / ms:.2f}x bitwise={same} "
            f"gate_and_up_per_{MODEL_MOE_LAYERS}_layers={2 * ms * MODEL_MOE_LAYERS:.2f}",
            flush=True,
        )
    ttnn.deallocate(h)
