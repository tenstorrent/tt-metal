# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One chip (G1): stock vs fused for the two decode fusions at the served shapes, bit-exact + trace-replay time.

swiglu: the column-TP shared expert glue (tt/fused_swiglu_glue.py) at T = 4 / 5 / 6 / 8 / 10 / 12 / 16 / 20 / 24 / 32 (B=4 / 8 / 16 verify and drafter rows), ic = 288 (one mesh column's slice of 2304):
    the glue alone (2 slices + multiply vs one program) and the whole ``DSV41SharedExpertColTP.forward`` with random bfp8 weights, flag off vs on.
step_state: ``DSV41PagedStepState.build`` with compact [P, 64] tables at the rel8 1M max_pos (tt/fused_step_state.py) for the window / ratio 2 /
    ratio 1 kinds at T = 4 / 6 / 8 / 12 / 16 / 24 (B=4 / 8 / 16, k = 3 / 5), positions from a [T, 32] int32 ctrl tensor exactly as the spec decoder slices them, flag off vs on.
Every output compared bit for bit (bf16 / fp32 as integer views: catches -0.0 vs +0.0). Then each variant is captured K times in one trace and
replayed (DECFUSE_REPS replays after a warm one): per-call time = replay wall / K; outputs of the replayed trace compared with the eager ones.
step_state also times DSV41_FUSE_STEP_STATE=2 (persistent outputs, rope-only rewrites after a full build at other positions).
Env: DECFUSE_K (calls per trace, default 32), DECFUSE_REPS (default 20), DECFUSE_ONLY (swiglu / step_state), DECFUSE_SS_CORES (comma list of fused
core counts timed, default 32,64), DECFUSE_OUT (json results).
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_step_state as FSS
from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as FSG
from models.demos.blackhole.deepseek_v41_flash.tt.paged_attention import DSV41PagedStepState
from models.demos.blackhole.deepseek_v41_flash.tt.rope_compact import CompactRope
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP
from ttnn import _ttnn

K = int(os.environ.get("DECFUSE_K", "32"))
REPS = int(os.environ.get("DECFUSE_REPS", "20"))
ONLY = os.environ.get("DECFUSE_ONLY", "swiglu,step_state").split(",")
SS_CORES = [int(c) for c in os.environ.get("DECFUSE_SS_CORES", "32,64").split(",")]
OUT = os.environ.get("DECFUSE_OUT", "")
P_MAX = 1048832  # rel8 DSV41_SPEC_MAX_CTX: max_pos of the step-state tables
DIM, IC, LIMIT = 5120, 288, 10.0
RES = {"swiglu": [], "step_state": []}


def _log(m):
    print(m, flush=True)


def _down(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _bits(t):
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _same(a, b):
    a, b = _down(a), _down(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, f"shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
    eq = torch.equal(_bits(a), _bits(b))
    if eq:
        return True, "bit-exact"
    d = (_bits(a) != _bits(b)).sum().item()
    return False, f"{d} of {a.numel()} differ, max abs {(a.double() - b.double()).abs().max().item():.3g}"


def _ops():
    return int(_ttnn.get_device_operation_id())


def _trace_time(md, fn, k=K, reps=REPS):
    """fn captured k times in one trace; (ms per call, last call's output of the trace, programs per call)."""
    o0 = _ops()
    fn()  # eager warm (program cache) right before the capture
    ttnn.synchronize_device(md)
    progs = _ops() - o0
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    outs = [fn() for _ in range(k)]
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ms = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ms.append((time.perf_counter() - t) / reps / k * 1e3)
    return statistics.median(ms), outs[-1], tid, progs


PARAMS = [pytest.param({"l1_small_size": 16384, "trace_region_size": 400_000_000}, id="t")]


# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_swiglu_one_chip(mesh_device):
    if "swiglu" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    md = mesh_device
    rep = ttnn.ReplicateTensorToMesh(md)
    act_a = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MINIMUM, LIMIT), ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)]
    act_b = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MINIMUM, LIMIT), ttnn.UnaryWithParam(ttnn.UnaryOpType.MAXIMUM, -LIMIT)]

    def stock(gu):  # tt/shared_expert_tp.py forward, the three glue programs
        g, u = gu[:, :, :, :IC], gu[:, :, :, IC:]
        return ttnn.multiply(
            g,
            u,
            input_tensor_a_activations=act_a,
            input_tensor_b_activations=act_b,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    g = torch.Generator().manual_seed(0)
    w0 = torch.randn(1, 1, DIM, IC, generator=g) * 0.02
    w1 = torch.randn(1, 1, DIM, IC, generator=g) * 0.02
    w2 = torch.randn(1, 1, IC, DIM, generator=g) * 0.02
    se = DSV41SharedExpertColTP(md, w0, w1, w2)
    assert se.ic == IC
    ok_all = True
    # verify rows T = users per mesh row x (k + 1): B=4 4 / 6, B=8 8 / 12, B=16 16 / 24; drafter rows 5 x users per row: 5 / 10 / 20
    for T in (4, 5, 6, 8, 10, 12, 16, 20, 24, 32):
        x = torch.randn(1, 1, T, 2 * IC, generator=g) * 4.0  # ~1 % of values outside the +-10 clamp
        edges = torch.tensor([10.0, -10.0, 12.5, -37.0, 0.0, -0.0, 9.9375, -10.0625])
        x[0, 0, 0, : len(edges)] = edges
        x[0, 0, 0, IC : IC + len(edges)] = edges
        gu = ttnn.from_torch(
            x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        assert FSG.applies(gu, IC, ttnn.bfloat16)
        a_s = stock(gu)
        n0 = md.num_program_cache_entries()
        a_f = FSG.swiglu_glue(gu, IC, LIMIT)
        n1 = md.num_program_cache_entries()
        a_f2 = FSG.swiglu_glue(gu, IC, LIMIT)
        n2 = md.num_program_cache_entries()
        ok, why = _same(a_s, a_f)
        ok2, _ = _same(a_f, a_f2)
        # whole forward through the call site, flag off vs on
        h = ttnn.from_torch(
            torch.randn(1, 1, T, DIM, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        os.environ["DSV41_FUSE_SWIGLU_GLUE"] = "0"
        y_s = se.forward(h)
        os.environ["DSV41_FUSE_SWIGLU_GLUE"] = "1"
        y_f = se.forward(h)
        os.environ["DSV41_FUSE_SWIGLU_GLUE"] = "0"
        okf, whyf = _same(y_s, y_f)
        # trace-replay time: glue alone, then the whole forward
        t_s, tr_s, tid_s, p_s = _trace_time(md, lambda: stock(gu))
        t_f, tr_f, tid_f, p_f = _trace_time(md, lambda: FSG.swiglu_glue(gu, IC, LIMIT))
        okr, _ = _same(tr_f, a_s)
        okr_s, _ = _same(tr_s, a_s)
        os.environ["DSV41_FUSE_SWIGLU_GLUE"] = "0"
        tF_s, _, tidF_s, pF_s = _trace_time(md, lambda: se.forward(h))
        os.environ["DSV41_FUSE_SWIGLU_GLUE"] = "1"
        tF_f, trF_f, tidF_f, pF_f = _trace_time(md, lambda: se.forward(h))
        os.environ["DSV41_FUSE_SWIGLU_GLUE"] = "0"
        okF, _ = _same(trF_f, y_s)
        for tid in (tid_s, tid_f, tidF_s, tidF_f):
            ttnn.release_trace(md, tid)
        row = dict(
            T=T, glue_bitexact=ok, glue_detail=why, fused_repeat_equal=ok2, cache_entries_first=n1 - n0,
            cache_entries_second=n2 - n1, forward_bitexact=okf, forward_detail=whyf, replay_equal=okr and okr_s and okF,
            glue_stock_us=round(t_s * 1e3, 2), glue_fused_us=round(t_f * 1e3, 2), glue_programs=(p_s, p_f),
            fwd_stock_us=round(tF_s * 1e3, 2), fwd_fused_us=round(tF_f * 1e3, 2), fwd_programs=(pF_s, pF_f),
        )
        RES["swiglu"].append(row)
        _log("DECFUSE_SWIGLU " + json.dumps(row))
        ok_all &= ok and ok2 and okf and okr and okr_s and okF and (n2 - n1) == 0
    if OUT:
        json.dump(RES, open(OUT + ".swiglu.json", "w"), indent=1)
    assert ok_all


# ---------------------------------------------------------------------------------------------------------------------------------
def _tables(md, P):
    """compact [P, 64] cos / sin tables like the model's (angle = position x inverse frequency, so position 0 has sin = +0.0 exactly)."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    C = torch.empty(P, 64, dtype=torch.bfloat16)
    S = torch.empty(P, 64, dtype=torch.bfloat16)
    step = 1 << 16
    for a in range(0, P, step):
        p = torch.arange(a, min(P, a + step), dtype=torch.float64).reshape(-1, 1)
        ang = (p * inv.reshape(1, -1)).repeat_interleave(2, dim=1)
        C[a : a + step] = torch.cos(ang).to(torch.bfloat16)
        S[a : a + step] = torch.sin(ang).to(torch.bfloat16)
    rope = object.__new__(CompactRope)
    rope.md, rope.max_pos, rope._pad, rope.sharded = md, P, {}, False
    rope.t = {"C": rope._up(C), "S": rope._up(S)}
    return rope


def _ss(md, rope, T, ratio):
    ss = object.__new__(DSV41PagedStepState)
    ss.md, ss.T, ss.rows, ss.cols = md, T, 1, 1
    ss.ratio = ratio
    ss.with_indexer = ratio > 0  # model.use_indexer in the 1M build
    ss.per_user_valid = ratio > 0
    ss.max_pos, ss.rope, ss.t = rope.max_pos, rope, {}
    return ss


def _positions(T, n, P, seed):
    """B=T/n users of n consecutive block positions (the spec runner's rows), plus the edge positions in the first users."""
    g = torch.Generator().manual_seed(seed)
    U = max(1, T // n)
    base = torch.randint(0, P - n, (U,), generator=g)
    base[0] = 0 if U > 1 else 1020  # (one user per mesh row at B=4: cross 1023 / 1024 there)
    if U > 1:
        base[1] = 1020  # crosses 1023 / 1024 (ratio 2 rounding, valid clamp at 512 entries)
    if U > 2:
        base[2] = P - n  # last positions of the table
    pos = (base.reshape(U, 1) + torch.arange(n).reshape(1, n)).reshape(-1)[:T]
    return pos.to(torch.int32)


def _pos_dev(md, pos, mode):
    """mode 'ctrl': [T, 32] int32 ctrl, pos = reshape(slice(ctrl, col 1), [T]) as tt/spec_decoder.py; 'flat': a [T] int32 upload."""
    T = int(pos.shape[0])
    rep = ttnn.ReplicateTensorToMesh(md)
    if mode == "flat":
        return ttnn.from_torch(
            pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )
    ctrl = torch.zeros(T, 32, dtype=torch.int32)
    ctrl[:, 0] = 7
    ctrl[:, 1] = pos
    c = ttnn.from_torch(
        ctrl, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
    )
    return ttnn.reshape(ttnn.slice(c, [0, 1], [T, 2]), [T])


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_step_state_one_chip(mesh_device):
    if "step_state" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    md = mesh_device
    os.environ.setdefault("DSV41_ROPE_FULL_FUSE", "1")  # the rel8 production stock path (rope_full for the rows-layout W=512 tables)
    rope = _tables(md, P_MAX)
    ok_all = True
    # T = U * n: B=4 (U=1) 4 / 6, B=8 (U=2) 8 / 12, B=16 (U=4) 16 / 24 at k = 3 / 5 (n = k + 1)
    cases = [(r, T, n) for r in (0, 2, 1) for T, n in ((4, 4), (6, 6), (8, 4), (12, 6), (16, 4), (24, 6))]
    for ratio, T, n in cases:
        ss = _ss(md, rope, T, ratio)
        pos_t = _positions(T, n, P_MAX, seed=T * 7 + ratio)
        for mode in ("ctrl", "flat"):
            pos = _pos_dev(md, pos_t, mode)
            layout = f"{pos.buffer_num_pages()} pages x {pos.buffer_page_size()} B"
            os.environ["DSV41_FUSE_STEP_STATE"] = "0"
            o0 = _ops()
            st_s = ss.build(pos)
            ttnn.synchronize_device(md)
            os.environ["DSV41_FUSE_STEP_STATE"] = "1"
            st_f = ss.build(pos)
            assert st_f is not None and "Ch" in st_f
            n0 = md.num_program_cache_entries()
            st_f2 = ss.build(pos)
            n1 = md.num_program_cache_entries()
            os.environ["DSV41_FUSE_STEP_STATE"] = "0"
            keys = sorted(set(st_s) - {"pos"})
            assert sorted(set(st_f) - {"pos"}) == keys, (sorted(st_f), keys)
            detail = {k: _same(st_s[k], st_f[k]) for k in keys}
            rep_eq = all(_same(st_f[k], st_f2[k])[0] for k in keys)
            exact = all(v[0] for v in detail.values())
            row = dict(
                ratio=ratio, T=T, pos_mode=mode, pos_layout=layout, keys=len(keys), bitexact=exact,
                diffs={k: v[1] for k, v in detail.items() if not v[0]}, repeat_equal=rep_eq, cache_growth_second=n1 - n0,
            )
            if mode == "ctrl":  # timing on the production pos layout
                os.environ["DSV41_FUSE_STEP_STATE"] = "0"
                t_s, tr_s, tid_s, p_s = _trace_time(md, lambda: ss.build(pos))
                os.environ["DSV41_FUSE_STEP_STATE"] = "1"
                row["stock_us"], row["stock_programs"] = round(t_s * 1e3, 2), p_s
                replay_ok = all(_same(tr_s[k], st_s[k])[0] for k in keys)
                ttnn.release_trace(md, tid_s)
                for nc in SS_CORES:
                    os.environ["DSV41_FUSE_STEP_STATE_CORES"] = str(nc)
                    t_f, tr_f, tid_f, p_f = _trace_time(md, lambda: ss.build(pos))
                    row[f"fused_us_c{nc}"] = round(t_f * 1e3, 2)
                    row["fused_programs"] = p_f
                    replay_ok &= all(_same(tr_f[k], st_s[k])[0] for k in keys)
                    ttnn.release_trace(md, tid_f)
                os.environ.pop("DSV41_FUSE_STEP_STATE_CORES", None)
                # DSV41_FUSE_STEP_STATE=2: a full build at other positions writes the persistent outputs, then rope-only builds here
                ss2 = _ss(md, rope, T, ratio)
                pos_b = _pos_dev(md, _positions(T, n, P_MAX, seed=T * 7 + ratio + 1000), "ctrl")
                os.environ["DSV41_FUSE_STEP_STATE"] = "2"
                ss2.build(pos_b)
                st_p = ss2.build(pos)
                d2 = {k: _same(st_s[k], st_p[k]) for k in keys}
                t_p, tr_p, tid_p, p_p = _trace_time(md, lambda: ss2.build(pos))
                rep2 = all(_same(tr_p[k], st_s[k])[0] for k in keys)
                ttnn.release_trace(md, tid_p)
                row.update(
                    persist_bitexact=all(v[0] for v in d2.values()),
                    persist_diffs={k: v[1] for k, v in d2.items() if not v[0]},
                    persist_replay_equal=rep2,
                    persist_us=round(t_p * 1e3, 2),
                    persist_programs=p_p,
                )
                ok_all &= row["persist_bitexact"] and rep2
                os.environ["DSV41_FUSE_STEP_STATE"] = "0"
                row["replay_equal"] = replay_ok
                ok_all &= replay_ok
            RES["step_state"].append(row)
            _log("DECFUSE_STEP_STATE " + json.dumps(row))
            ok_all &= exact and rep_eq and n1 - n0 == 0
    if OUT:
        json.dump(RES, open(OUT + ".step_state.json", "w"), indent=1)
    assert ok_all
