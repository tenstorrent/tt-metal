# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One Hy4-preview MoE layer with the routed experts SLICED over the sequence axis on shared tensors
(``TtMoe(hy4_shared_experts=...)``, ``tt/hy4/shared_experts.py``; goal50/SHARED_EXPERTS.md step 2) next to the
whole-expert layer the stack runs today, on the 8x4 Galaxy, real weights and the 4K golden prompt of
``tests/pcc/test_hy4_moe.py`` (its inputs, reference and helpers).

The shared tensors are the fused decode model's tp8g4 container in the shared order: per chip (mesh row r, column g)
the channels [256 r, 256 r + 256) of the experts [64 g, 64 g + 64), built here from the checkpoint with
``fused/moe/prepare.chip_weights`` and ``fused/moe/layout`` (order "shared"), BFP4 packed on the host.

Checked: the routed and the final output of both layers against the HF reference on the golden picks, and the sliced
layer against the whole-expert one. The sliced layer runs in each form of ``HY4_SHARE_VARIANTS``, by default the
path with no trim and then the serving form's trims (``out,skip,xg,unit``): every form's final output, eager and as
a trace's replay, must be the FIRST form's eager output in every bit (the trims move the same rows and the unit
program runs the op's arithmetic; a form that needs another build, ``xidx`` / ``fused``, is held to a PCC instead).
The golden prompt's picks must fit the dispatch buffer of the capacity factor under test (``HY4_SHARE_CAPACITY``;
default: the picks a token, the sliced layers' own default, where every pass fits):
the host counts them before anything runs; an overfull column is tests/hy4/test_hy4_sliced_cell.py's case.
``HY4_SHARE_CAPACITY_ALSO`` (e.g. ``4`` beside the default 8): one more sliced layer a factor named, on
the same shared tensors in the same session; every form's output of such a layer, eager and replayed, must be the
first sliced layer's output of that form in every bit (the buffer's size changes no value while nothing overflows),
and its times are logged beside the others.
Timed: each layer's forward (wall, launch to synchronize, program cache warm, ``HY4_SHARE_REPEATS`` runs), and with
``HY4_SHARED_STAGE_TIMES=1`` the sliced path's stages.

    HY4_MOE_TTNN_CACHE=<dir> ... -k sliced          (HY4_SHARE_WHOLE=0 skips the whole-expert layer)
Log lines start with HY4_G50S."""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference import hy4_moe as ref
from models.demos.deepseek_v3_d_p.tests.pcc import test_hy4_moe as base
from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import SharedExpertTensors, TtSlicedRoutedExperts, buffer_rows
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    compute_constants,
    extract_mesh_config,
    get_sp_mesh_composer,
    moe_transport_arg,
    routed_expert_combine_overlap_arg,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe import TtMoe
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, gate_bias_centered, gate_bias_fp32
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import ROUTED_EXPERT_ACTIVATION_BY_NAME
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

CFG = base.CFG
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
LAYER = int(os.environ.get("HY4_SHARE_LAYER", "1"))
REPEATS = int(os.environ.get("HY4_SHARE_REPEATS", "3"))
WHOLE = os.environ.get("HY4_SHARE_WHOLE", "1") != "0"
SPLIT = "tp8g4"
TRACED = os.environ.get("HY4_SHARE_TRACE", "1") != "0"
# an item: "<gather processors>:<x gathered as rows>[:<HY4_SHARED_TRIMS names joined by +>]"; the first is the
# reference of the others (default: no trim, then the serving form's)
VARIANTS = [
    tuple(int(v) for v in item.split(":")[:2]) + (item.split(":")[2].replace("+", ",") if item.count(":") > 1 else "",)
    for item in os.environ.get("HY4_SHARE_VARIANTS", "1:0,1:0:out+skip+xg+unit").split(",")
]
CAPACITY = int(os.environ.get("HY4_SHARE_CAPACITY", CFG.NUM_EXPERTS_PER_TOKEN))
# more sliced layers in the same session, one a capacity factor named here, each held to the first one's outputs
CAPACITY_ALSO = [int(v) for v in os.environ.get("HY4_SHARE_CAPACITY_ALSO", "").split(",") if v]
INEXACT = {"xidx", "fused"}  # trims of another build: not held to the reference bit for bit
TRACE_REPLAYS = int(os.environ.get("HY4_SHARE_TRACE_REPLAYS", "10"))


def shared_tensors(mesh_device, gate_up, down):
    """The layer's routed experts as the decode model's shared-order mesh tensors (routed entries only)."""
    from models.experimental.hy4_preview.fused.moe import layout as L
    from models.experimental.hy4_preview.fused.moe import prepare

    share = prepare.split_share(SPLIT)
    shards = {"gate_up": [], "down": []}
    for chip in range(mesh_device.get_num_devices()):
        gate, up, dn = prepare.chip_weights(gate_up, down, SPLIT, chip, routed=gate_up.shape[0])
        host = lambda s: ttnn.from_torch(s[None, None], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        shards["gate_up"].append(host(L.gate_up_stream(gate, up, share, order="shared")))
        shards["down"].append(host(L.down_stream(dn, share, order="shared")))
    to_mesh = lambda hosts: ttnn.to_device(
        ttnn.from_host_shards(hosts, mesh_device.shape), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return SharedExpertTensors(to_mesh(shards["gate_up"]), to_mesh(shards["down"]), routed=gate_up.shape[0] // 4)


def build(mesh_device, device_params, sp_axis, w, S, H, cache, layer, shared=None, capacity=2, sliced_capacity=None):
    sp = mesh_device.shape[sp_axis]
    mesh_config = extract_mesh_config(mesh_device, sp_axis)
    experts_per_chip, metadata_len, max_buffer, max_per_expert = compute_constants(
        S // sp,
        CFG.NUM_ROUTED_EXPERTS,
        CFG.NUM_EXPERTS_PER_TOKEN,
        mesh_device.get_num_devices(),
        mesh_config.dispatch_group_size,
        capacity,
    )
    return TtMoe(
        mesh_device=mesh_device,
        dispatch_group_size=mesh_config.dispatch_group_size,
        num_dispatch_groups=mesh_config.num_dispatch_groups,
        experts_per_chip=experts_per_chip,
        num_routed_experts=CFG.NUM_ROUTED_EXPERTS,
        num_experts_per_tok=CFG.NUM_EXPERTS_PER_TOKEN,
        metadata_len=metadata_len,
        max_dispatched_tokens_per_expert=max_per_expert,
        max_dispatch_buffer_token_size=max_buffer,
        seq_len_per_chip=S // sp,
        gate_weights=w["gate"],
        emb_dim=H,
        hidden_dim=CFG.MOE_INTERMEDIATE_SIZE,
        n_expert_groups=CFG.NUM_EXPERT_GROUPS,
        n_limited_groups=CFG.NUM_LIMITED_GROUPS,
        route_scale=CFG.ROUTE_SCALE,
        dispatch_fwd_vc_pages=CFG.MOE_FWD_VC_PAGES,
        combine_fwd_vc_pages=CFG.MOE_FWD_VC_PAGES,
        num_links=2,
        topology=per_axis_topology(device_params["fabric_config"]),
        routed_expert_weights=None if shared is not None else w["routed"],
        shared_expert_weights=w["shared"],
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=ttnn.bfloat4_b,
        routed_expert_activation=ROUTED_EXPERT_ACTIVATION_BY_NAME[CFG.ROUTED_EXPERT_ACTIVATION],
        routed_expert_hybrid_token_threshold=CFG.ROUTED_EXPERT_HYBRID_TOKEN_THRESHOLD,
        shared_expert_activations_dtype=ttnn.bfloat16,
        shared_expert_weights_dtype=ttnn.bfloat8_b,
        shared_expert_activation=CFG.SHARED_EXPERT_ACTIVATION,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        gate_bias_centered=gate_bias_centered(CFG),
        gate_bias_fp32=gate_bias_fp32(CFG),
        weight_cache_path=cache,
        layer_idx=layer,
        # the transports the stack's Hy4 config runs (tt_prefill_block.py)
        moe_transport=moe_transport_arg(CFG),
        overlap_routed_expert_with_combine=routed_expert_combine_overlap_arg(CFG),
        sp_axis=sp_axis,
        shared_expert_2d_tp=True,
        hy4_shared_experts=shared,
        hy4_shared_capacity_factor=CAPACITY if sliced_capacity is None else sliced_capacity,
    )


def _set_form(moe, variant, name):
    """The sliced layer switched to a form of HY4_SHARE_VARIANTS; its label."""
    from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import _trims

    moe.hy4_sliced.gather_processors, moe.hy4_sliced.x_row_major_gather = variant[0], bool(variant[1])
    moe.hy4_sliced.trims = _trims(variant[2])
    return (
        f"{name} [gather on {variant[0]} processor(s), x gathered as {'rows' if variant[1] else 'tiles'}, "
        f"trims {variant[2] or 'none'}]"
    )


TRACE_REGION = 96 << 20
_mesh = base.MESHES[0]
MESH = pytest.param(
    _mesh.values[0],
    dict(_mesh.values[1], trace_region_size=TRACE_REGION),
    _mesh.values[2],
    marks=_mesh.marks,
    id=_mesh.id,
)


def traced_ms(mesh_device, moe, tx, replays):
    """ms per replay of the layer's forward captured as a trace: `replays` back to back, one synchronize."""
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out, _ = moe(tx)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    ms = (time.perf_counter() - t0) * 1e3 / replays
    ttnn.release_trace(mesh_device, trace_id)
    return ms, out


@pytest.mark.parametrize("mesh_device, device_params, sp_axis", [MESH], indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(3600)
def test_hy4_sliced_moe(mesh_device, device_params, sp_axis):
    layer = LAYER
    golden = base._golden(layer)
    ckpt = base._ckpt()
    w = base._moe_weights(ckpt, layer)
    x = golden["hn"].to(torch.bfloat16)
    rows = int(os.environ.get("HY4_SHARE_ROWS", "0"))  # (a pass of fewer rows: the golden's first rows)
    if rows:
        golden = {k: (v[:rows] if k in ("hn", "topk_idx", "topk_w") else v) for k, v in golden.items()}
        x = x[:rows]
    S, H = x.shape
    picks = golden["topk_idx"].long()
    r_routed = ref.routed_moe(x, picks, golden["topk_w"], w["gate_up"], w["down"], limit=CFG.SWIGLU_LIMIT)
    r_shared = ref.swiglu_mlp(x, w["shared"]["gate_proj"], w["shared"]["up_proj"], w["shared"]["down_proj"])
    counts = torch.bincount(picks.flatten(), minlength=CFG.NUM_ROUTED_EXPERTS)
    logger.info(
        f"HY4_G50S layer {layer}, {S} tokens of the golden prompt: pairs per column group "
        f"{counts.reshape(4, 64).sum(1).tolist()} (busiest {counts.reshape(4, 64).sum(1).max() / S:.2f} S), busiest "
        f"whole-expert chip {int(counts.reshape(32, 8).sum(1).max())} ({counts.reshape(32, 8).sum(1).max() / S:.2f} S), "
        f"busiest expert {int(counts.max())}"
    )
    # the picks must fit the dispatch buffer: a pair past it is not dropped cleanly (tt/hy4/shared_experts.py "cap")
    least = min([CAPACITY] + CAPACITY_ALSO)
    rows = buffer_rows(S, least, CFG.NUM_ROUTED_EXPERTS // 4, CFG.NUM_EXPERTS_PER_TOKEN)
    over = TtSlicedRoutedExperts.overflows(picks, rows, CFG.NUM_ROUTED_EXPERTS // 4)
    assert not over, (
        f"capacity factor {least}: the dispatch buffer has {rows} rows and the golden picks need (column, rows) "
        f"{over}: this test compares outputs, an overfull column is test_hy4_sliced_cell.py's case"
    )
    cache = base.CACHE_ROOT / f"layer{layer}_bfp4_{mesh_device.shape[0]}x{mesh_device.shape[1]}_sp{sp_axis}"
    cache.mkdir(parents=True, exist_ok=True)

    def dram_free():
        return int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).total_bytes_free_per_bank) * 8 / 1e6

    free = [dram_free()]
    shared = shared_tensors(mesh_device, w["gate_up"], w["down"])
    free.append(dram_free())
    layers = {}
    layers["sliced"] = build(mesh_device, device_params, sp_axis, w, S, H, cache, layer, shared=shared)
    free.append(dram_free())
    if WHOLE:
        layers["whole"] = build(mesh_device, device_params, sp_axis, w, S, H, cache, layer)
        free.append(dram_free())
        layers = {"whole": layers["whole"], "sliced": layers["sliced"]}
    also = {}
    for factor in CAPACITY_ALSO:  # (after the DRAM line's layers: the same shared tensors, a buffer of another size)
        also[f"sliced, capacity {factor}"] = build(
            mesh_device, device_params, sp_axis, w, S, H, cache, layer, shared=shared, sliced_capacity=factor
        )
    layers.update(also)
    logger.info(
        f"HY4_G50S DRAM a chip, layer {layer}: the shared tensors (64 routed entries: gate | up and down) "
        f"{free[0] - free[1]:.1f} MB; the sliced layer's own tensors (gate, shared expert, tables) "
        f"{free[1] - free[2]:.1f} MB"
        + (f"; the whole-expert layer {free[2] - free[3]:.1f} MB (the same and its 8 whole experts)" if WHOLE else "")
    )
    del w

    got, ms, outputs = {}, {}, {}  # outputs: {layer name: {variant: {"eager" | "replay": the final output}}}
    for name, moe in layers.items():
        out, inter = moe(base._upload(x, mesh_device, sp_axis), return_intermediates=True)
        ttnn.synchronize_device(mesh_device)
        if MOCK:
            # (every form's programs compiled and placed: nothing runs, nothing is compared)
            forms = []
            for variant in VARIANTS if moe.hy4_sliced is not None else []:
                forms.append(_set_form(moe, variant, name))
                ttnn.deallocate(moe(base._upload(x, mesh_device, sp_axis))[0])
            logger.info(f"HY4_G50S {name}: built (mock)" + (f"; forms compiled: {forms}" if forms else ""))
            continue
        got[name] = {
            "final": base._download(out, mesh_device, sp_axis),
            "routed": base._download(inter.routed_output, mesh_device, sp_axis),
            "shared": base._download(inter.shared_output, mesh_device, sp_axis),
        }
        tt_idx = ttnn.to_torch(
            inter.gate_indices, mesh_composer=get_sp_mesh_composer(mesh_device, sp_axis), dtype=torch.int32
        ).reshape(S, -1)[:, : CFG.NUM_EXPERTS_PER_TOKEN]
        logger.info(
            f"HY4_G50S {name} layer {layer}: gate recall {base._recall(tt_idx, picks):.4f}, PCC vs the reference: "
            f"routed {base._pcc(r_routed, got[name]['routed']):.5f}, shared "
            f"{base._pcc(r_shared, got[name]['shared']):.5f}, final {base._pcc(r_routed + r_shared, got[name]['final']):.5f}"
        )
        # the sliced layer in each form of HY4_SHARE_VARIANTS ("<gather processors>:<x gathered as rows>", ..)
        variants = VARIANTS if moe.hy4_sliced is not None else [None]
        reference = None  # (label, the first form's eager output, whether it is held bit for bit)

        def held(label, variant, what, value):
            """``value`` against the first form's eager output: the count of values that differ in a bit, logged; an
            exact form must have none."""
            differ = int((reference[1] != value).sum())
            logger.info(
                f"HY4_G50S {label} layer {layer}: {what} against the eager output of {reference[0]}: {differ} of "
                f"{value.numel()} values differ in a bit ({int((reference[1] != value).any(dim=1).sum())} of "
                f"{value.shape[0]} tokens)"
            )
            if reference[2] and not INEXACT & set(variant[2].split(",")):
                assert differ == 0, f"{label}: {what} is not {reference[0]}'s in every bit ({differ} values)"

        for variant in variants:
            label = name if variant is None else _set_form(moe, variant, name)
            times = []
            for _ in range(REPEATS + 1):
                tx = base._upload(x, mesh_device, sp_axis)
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                o, _ = moe(tx)
                ttnn.synchronize_device(mesh_device)
                times.append((time.perf_counter() - t0) * 1e3)
                last = base._download(o, mesh_device, sp_axis)
                ttnn.deallocate(o)
            times = times[1:]  # (the first run of a form compiles its programs)
            same = base._pcc(got[name]["final"], last)
            logger.info(
                f"HY4_G50S {label} layer {layer}: forward {min(times):.2f} ms min of {REPEATS} "
                f"({[round(t, 2) for t in times]}; wall, launch to synchronize, eager); final against the first run's "
                f"PCC {same:.6f}"
            )
            ms[label] = times
            if variant is not None:
                outputs.setdefault(name, {})[variant] = {"eager": last}
                if reference is None:
                    reference = (label, last, not INEXACT & set(variant[2].split(",")))
                else:
                    held(label, variant, "the eager output", last)
            if TRACED:
                stage_times = getattr(moe.hy4_sliced, "stage_times", False)
                if moe.hy4_sliced is not None:
                    moe.hy4_sliced.stage_times = False  # no synchronize inside a trace
                tx = base._upload(x, mesh_device, sp_axis)
                t_ms, t_out = traced_ms(mesh_device, moe, tx, TRACE_REPLAYS)
                replayed = base._download(t_out, mesh_device, sp_axis)
                same = base._pcc(got[name]["final"], replayed)
                if variant is not None:
                    outputs[name][variant]["replay"] = replayed
                    held(label, variant, "the trace's replay", replayed)
                logger.info(
                    f"HY4_G50S {label} layer {layer}: forward as a trace {t_ms:.2f} ms a replay ({TRACE_REPLAYS} "
                    f"replays, one synchronize); its output against the eager one PCC {same:.6f}"
                )
                ms[label] = [t_ms]
                if moe.hy4_sliced is not None:
                    moe.hy4_sliced.stage_times = stage_times
            assert same > (0.999 if variant is not None and "fused" in variant[2] else 0.9999), label
    if MOCK:
        return
    for name in got:
        assert base._pcc(r_routed + r_shared, got[name]["final"]) >= base.MOE_PCC, name
    # a sliced layer of another capacity factor: every form's output is the first sliced layer's in every bit
    unequal = []
    for name in also:
        for variant, mine in outputs.get(name, {}).items():
            for what, value in mine.items():
                first = outputs["sliced"][variant][what]
                differ = int((first != value).sum())
                logger.info(
                    f"HY4_G50S capacity: {name}, trims {variant[2] or 'none'}, {what}, layer {layer}, {S} rows: "
                    f"{differ} of {value.numel()} values differ in a bit from the sliced layer of capacity {CAPACITY} "
                    f"({int((first != value).any(dim=1).sum())} of {value.shape[0]} tokens)"
                )
                if differ and not INEXACT & set(variant[2].split(",")):
                    unequal.append((name, variant[2], what, differ))
    assert not unequal, f"the dispatch buffer's size changed values: {unequal}"
    if "whole" in got:
        logger.info(
            f"HY4_G50S sliced against whole, layer {layer}: PCC routed "
            f"{base._pcc(got['whole']['routed'], got['sliced']['routed']):.5f}, final "
            f"{base._pcc(got['whole']['final'], got['sliced']['final']):.5f}"
        )
        for label, t in ms.items():
            if label != "whole":
                logger.info(
                    f"HY4_G50S {label}: {min(t):.2f} ms against {min(ms['whole']):.2f} ms of the whole-expert layer: "
                    f"{min(t) - min(ms['whole']):+.2f} ms a shared layer ({'traced replays' if TRACED else 'eager'})"
                )
