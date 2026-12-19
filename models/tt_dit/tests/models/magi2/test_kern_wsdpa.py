# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Temporary (stage 9 kern-wsdpa, not for the PR): the refiner's block-window attention (sparse_ring_sdpa with the
text blocks as side queries) alone at the full-size shape, in the model's lossless and low-precision configurations,
timed per variant.

One refiner sequence at 1088x1920 (latent 63x68x120, KW_TEXT text tokens, default 429: the t2v negative prompt),
8 q / 2 kv heads per device x 128, SP 8 x TP 4, structured inputs (q, k unit RMS). Configs as RefinerAttention:
lossless HiFi2 bf16 K / V; LP LoFi bf8 K / V (set_low_precision).

KW_PRECS: "lossless,lp". KW_VARIANTS: comma (or "+") separated "name" or "name:VAR=VAL;VAR=VAL" (environment variables
the op reads when it builds its program), each run in every precision with the program cache cleared. Per variant:
host-timed calls (KW_REPS), with KW_TRACE=1 traced loops of the op alone and of the whole window attention (ms per
call); PCC and RMSE/std vs the precision's first variant and vs fp32 torch on sampled windows (KW_REF=1). Under the
device profiler KW_REPS is the profiled call count; the op order is written to kw_ops.json."""

import functools
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.tests.models.magi2.common import FULL_SIZE
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH

pytestmark = FULL_SIZE


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> list[float]:
    a, b = expected.flatten().double(), out.flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    return [round(pcc, 7), round((torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item(), 6)]


def _variants() -> list[tuple[str, dict]]:
    out = []
    for item in [s for s in os.environ.get("KW_VARIANTS", "base").replace("+", ",").split(",") if s]:
        name, _, assigns = item.partition(":")
        out.append((name, dict(a.split("=", 1) for a in assigns.split(";") if a)))
    return out


def _side_spread(idx: int, nqc: int, nqh: int, side_first: int, group: int) -> tuple[int, int]:
    """sparse_balance::gqa_side_spread: unit idx -> (q head, q chunk)."""
    r = idx % (nqh * nqc)
    n = group * nqc
    rg = r % n
    head0 = (r // n) * group
    ns = group * (nqc - side_first)
    before = 0
    for j in range(ns):
        p = ((2 * j + 1) * n) // (2 * ns)
        if p == rg:
            return head0 + j % group, side_first + j // group
        before += 1 if p < rg else 0
    t = rg - before
    return head0 + t % group, t // group


def work_model(layout, nqh: int, group: int, n_side: int, cores: int, slots: int, k_chunk: int, devices=None):
    """Host model of sparse_ring_sdpa's work per core (GQA unit order with side spread, flat split, even passes of at
    most `slots`): pieces streamed, steps (members of a kv head keeping a piece, by width, groups of <= 128 score
    tiles) and score tiles. -> {device: [(pieces, steps, tiles, member_steps) per core]}."""
    import torch

    TILE = 32
    bps, nb_pad, sp = layout.bps, layout.nb_pad, layout.sp
    bpp = k_chunk // 128
    nqc = bps + n_side
    units = nqh * nqc
    base, rem = divmod(units, cores)
    counts = layout.counts.view(-1)  # [sp * nb_pad] real tokens per block
    tiles = ((counts + TILE - 1) // TILE).view(sp, nb_pad)[:, :bps]
    tiles = torch.nn.functional.pad(tiles, (0, (-bps) % bpp)).view(sp, -1, bpp)  # [shard, piece, block]
    mask = layout.mask[:, 0].bool()  # [sp, rows, sp * nb_pad]
    passes = -(-(base + (1 if rem else 0)) // slots)
    unit_of = [_side_spread(u, nqc, nqh, bps, group) for u in range(units)]
    out = {}
    for d in devices if devices is not None else range(sp):
        per_core = []
        start = 0
        for c in range(cores):
            n = base + (1 if c < rem else 0)
            pieces = steps = score = msteps = 0
            for p in range(passes):
                us = range(start + p * n // passes, start + (p + 1) * n // passes)
                mem = [unit_of[u] for u in us]
                kvh = torch.tensor([h // group for h, _ in mem])
                rows = torch.stack([mask[d, qc] for _, qc in mem])  # [m, sp * nb_pad]
                for s in range(sp):
                    kept = rows[:, s * nb_pad : s * nb_pad + bps].int()
                    kept = torch.nn.functional.pad(kept, (0, (-bps) % bpp)).view(len(mem), -1, bpp)
                    w = (kept * tiles[s][None]).sum(-1)  # [m, pieces] kept width in tiles
                    for h in kvh.unique().tolist():
                        wh = w[kvh == h]
                        live = (wh > 0).any(0)
                        pieces += int(live.sum())
                        for k in torch.nonzero(live).flatten().tolist():
                            ws = sorted(x for x in wh[:, k].tolist() if x > 0)
                            g = 0
                            for x in ws:
                                if g + 4 * x > 128:
                                    steps += 1
                                    g = 0
                                g += 4 * x
                                score += 4 * x
                                msteps += 1
                            steps += 1
            per_core.append((pieces, steps, score, msteps))
            start += n
        out[d] = per_core
    return out


@MESH
@pytest.mark.timeout(2400)
def test_window_sdpa_kern(mesh_device):
    from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref
    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as tr
    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_setup, text_slots
    from models.tt_dit.models.transformers.magi2.window_attention_magi2 import (
        BLOCK,
        RefinerWindowLayout,
        _side_out,
        _side_q,
        refiner_window_attention,
        window_k_chunk,
    )
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.magi2.common import HEAD_DIM, NUM_LINKS, SP_AXIS, attention_inputs
    from models.tt_dit.models.transformers.magi2.ops_magi2 import gather_buffers
    from models.tt_dit.utils import tensor

    n_text = int(os.environ.get("KW_TEXT", "429"))
    latent = tuple(int(x) for x in os.environ.get("KW_LATENT", "63,68,120").split(","))
    hq, hkv = tr.Q_HEADS // 4, tr.KV_HEADS // 4
    sp = tuple(mesh_device.shape)[SP_AXIS]
    scale = HEAD_DIM**-0.5
    reps = int(os.environ.get("KW_REPS", "5"))
    traced = os.environ.get("KW_TRACE", "1") == "1"
    profiling = os.environ.get("TT_METAL_PROFILER_MID_RUN_DUMP") == "1"

    geometry = ref.RefinerWindowGeometry(latent, tr.BLOCK_SIZES, tr.RADIUS, n_text)
    layout = (RefinerWindowLayout(geometry, sp, parts=4, text_blocks=-(-text_slots(n_text) // BLOCK))
              if os.environ.get("KW_LAYOUT") == "spatial" else tr.window_layout(geometry, sp, 4, -(-text_slots(n_text) // BLOCK)))
    k_chunk = int(os.environ.get("KW_K", window_k_chunk(layout.rows_per_shard, tr.K_CHUNK)))
    logger.info(f"KW geometry: {geometry.n_video} video + {n_text} text tokens, {geometry.n_windows} windows "
                f"{geometry.grid}, {layout.bps} blocks / {layout.rows_per_shard} rows per device, K chunk {k_chunk}, "
                f"text blocks {layout.side_local} on shard {layout.side_shard}")  # fmt: skip
    if os.environ.get("KW_MODEL", "1") == "1":
        n_side = len(layout.side_local)
        for slots in [int(x) for x in os.environ.get("KW_MODEL_SLOTS", "5,4").split(",")]:
            t0 = time.time()
            wm = work_model(layout, hq, hq // hkv, n_side, tr.WORKER_GRID[0] * tr.WORKER_GRID[1], slots, k_chunk,
                            devices=[0, 3, layout.side_shard])  # fmt: skip
            for d, pc in wm.items():
                cols = list(zip(*pc))
                stats = {nm: (round(sum(c) / len(c)), max(c)) for nm, c in zip(("pieces", "steps", "tiles", "msteps"), cols)}
                busiest = max(range(len(pc)), key=lambda i: pc[i][2])
                logger.info(f"KW MODEL slots {slots} device {d}: mean / max per core {stats}; busiest core {busiest} "
                            f"{pc[busiest]} ({time.time() - t0:.0f} s)")  # fmt: skip
    gen = torch.Generator().manual_seed(5)
    q, k, v = attention_inputs(os.environ.get("KW_INPUTS", "structured"), hq, hkv, geometry.n_tokens, gen)
    axes = [SP_AXIS, None, None, None]
    tq, tk16, tv16 = (tensor.from_torch(layout.to_rows(t), device=mesh_device, mesh_axes=axes) for t in (q, k, v))
    tk8, tv8 = ttnn.typecast(tk16, ttnn.bfloat8_b), ttnn.typecast(tv16, ttnn.bfloat8_b)
    routing = layout.upload(mesh_device, hq, SP_AXIS)
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)

    nw = geometry.n_windows
    windows = sorted({0, nw - 1, geometry.grid[2] - 1, nw // 2, nw - geometry.grid[2]}
                     | set(torch.randint(0, nw, (40,), generator=gen).tolist()))  # fmt: skip
    ref_rows = None

    def expected_for(kv8: bool):
        nonlocal ref_rows
        kk, vv = k, v
        if kv8:
            kk, vv = (layout.from_rows(tensor.to_torch(ttnn.typecast(t, ttnn.bfloat16), mesh_axes=axes))
                      for t in (tk8, tv8))  # fmt: skip
        rows, exp = ref.refiner_window_attention(q, kk, vv, geometry, windows, True, scale)
        ref_rows = rows
        return exp

    def config(prec: str):
        pc, compute, offset = sdpa_setup(mesh_device, q_chunk=BLOCK, k_chunk=k_chunk, reserve="column",
                                         worker=tr.WORKER_GRID)  # fmt: skip
        if prec == "lp":
            compute = ttnn.init_device_compute_kernel_config(
                mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                fp32_dest_acc_en=False, packer_l1_acc=False)  # fmt: skip
        return pc, compute, offset, f"{prec} q{BLOCK} k{k_chunk} grid{tr.WORKER_GRID}"

    def traced_ms(call, n: int = 6) -> float:
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        ys = [call() for _ in range(n)]
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        tt = []
        for _ in range(3):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            tt.append((time.perf_counter() - t0) * 1000 / n)
        ttnn.release_trace(mesh_device, tid)
        for t in ys:
            ttnn.deallocate(t)
        return round(min(tt), 3)

    sparse_op = ttnn.transformer.sparse_ring_sdpa
    res, op_order = {}, []
    for prec in [p for p in os.environ.get("KW_PRECS", "lossless,lp").split(",") if p]:
        kv8 = prec == "lp"
        kk, vv = (tk8, tv8) if kv8 else (tk16, tv16)
        expected = expected_for(kv8) if os.environ.get("KW_REF", "1") == "1" else None
        first = None
        for name, env in _variants():
            old = {key: os.environ.get(key) for key in env}
            os.environ.update(env)
            mesh_device.clear_program_cache()
            pc, compute, offset, desc = config(prec)
            # KW_QPP: the op's q_blocks_per_pass (Q blocks per core per pass), in every call of this variant
            qpp = int(os.environ["KW_QPP"]) if os.environ.get("KW_QPP") else None
            ttnn.transformer.sparse_ring_sdpa = (
                functools.partial(sparse_op, q_blocks_per_pass=qpp) if qpp else sparse_op
            )
            desc += f" qpp{qpp}" if qpp else ""

            def full():
                return refiner_window_attention(tq, kk, vv, routing, ccl_manager=ccl, sp_axis=SP_AXIS,
                                                program_config=pc, compute_kernel_config=compute,
                                                ccl_core_grid_offset=offset)  # fmt: skip

            side_q = _side_q(tq, routing, ccl, SP_AXIS)
            side_out = _side_out(ccl, hq, side_q.shape[2], HEAD_DIM)
            bufs = [gather_buffers(ccl, kk, SP_AXIS) for _ in range(2)]  # the two pairs, alternated as the model does
            n_calls = [0]

            def op_only():
                buf_k, buf_v = bufs[n_calls[0] % 2]
                n_calls[0] += 1
                return ttnn.transformer.sparse_ring_sdpa(
                    tq, kk, vv, routing.block_mask, persistent_output_buffer_k=buf_k, persistent_output_buffer_v=buf_v,
                    logical_n=routing.logical_n, program_config=pc, compute_kernel_config=compute, dim=2,
                    multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(SP_AXIS), num_links=ccl.num_links,
                    cluster_axis=SP_AXIS, mesh_device=mesh_device, topology=ccl.topology,
                    subdevice_id=ccl.ccl_sub_device_id, ccl_core_grid_offset=offset, use_column_major_ccl=True,
                    block_size=BLOCK, block_counts=routing.block_counts, kv_chains=False, side_q=side_q,
                    side_out=side_out)  # fmt: skip

            key = f"{prec}/{name}"
            try:
                y = full()  # compile
                ttnn.synchronize_device(mesh_device)
                out = layout.from_rows(tensor.to_torch(y, mesh_axes=axes).float())
                ttnn.deallocate(y)
                times = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    y = op_only()
                    ttnn.synchronize_device(mesh_device)
                    times.append((time.perf_counter() - t0) * 1000)
                    ttnn.deallocate(y)
                op_order.append([key, 1 + reps])
                entry = {"config": desc, "env": env, "op_ms_min": round(min(times), 3),
                         "op_ms_mean": round(sum(times) / len(times), 3)}  # fmt: skip
                if traced and not profiling:
                    for label, call in (("traced_op_ms", op_only), ("traced_full_ms", full)):
                        try:
                            entry[label] = traced_ms(call)
                        except Exception as e:  # noqa: BLE001 - recorded
                            entry[label] = f"err {type(e).__name__}: {str(e)[:200]}"
                if first is None:
                    first = out
                else:
                    entry["vs_first"] = _metrics(out, first)
                    entry["bit_identical_first"] = bool(torch.equal(out, first))
                if expected is not None:
                    is_text = ref_rows >= geometry.n_video
                    got = out[:, ref_rows]
                    entry["vs_torch"] = _metrics(got, expected)
                    entry["vs_torch_video"] = _metrics(got[:, ~is_text], expected[:, ~is_text])
                    entry["vs_torch_text"] = _metrics(got[:, is_text], expected[:, is_text])
                res[key] = entry
            except Exception as e:  # noqa: BLE001 - recorded
                res[key] = f"err {type(e).__name__}: {str(e)[:300]}"
            ttnn.deallocate(side_q)
            for name_, value in old.items():
                if value is None:
                    os.environ.pop(name_, None)
                else:
                    os.environ[name_] = value
            if profiling:
                ttnn.ReadDeviceProfiler(mesh_device)  # one dump per variant keeps the buffer from filling
            logger.info(f"KW VARIANT {key}: {res[key]}")
    ttnn.transformer.sparse_ring_sdpa = sparse_op
    mesh_device.clear_program_cache()
    logger.info(f"KW SUMMARY {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "kw.json"), "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.join(out_dir, "kw_ops.json"), "w") as f:
            json.dump(op_order, f)
    bad = [n for n, r in res.items() if isinstance(r, str)]
    assert not bad, f"variants failed: {bad}"
