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
owner_cmp / key_chain / engram_gate (tt/fused_owner_cmp.py, fused_key_chain.py, fused_engram_gate.py) at every covered shape: the stock chain of
    the call site vs the fused program, default and *_EXACT forms. Bit for bit where the form claims it; otherwise PCC vs stock and max abs vs a
    float64 reference for both. Engram also checks the zero padding rows and the reuse of its persistent output buffer.
Env: DECFUSE_K (calls per trace, default 32), DECFUSE_REPS (default 20), DECFUSE_ONLY (swiglu / step_state / owner_cmp / key_chain / engram_gate),
DECFUSE_SS_CORES (comma list of fused core counts timed, default 32,64), DECFUSE_OUT (json results).
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import attention as ATT
from models.demos.blackhole.deepseek_v41_flash.tt import fused_engram_gate as FEG
from models.demos.blackhole.deepseek_v41_flash.tt import fused_key_chain as FKC
from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as FSG
from models.demos.blackhole.deepseek_v41_flash.tt.engram import DSV41DeviceEngram
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import _pair_swap_matrix
from models.demos.blackhole.deepseek_v41_flash.tt.paged_attention import DSV41PagedStepState
from models.demos.blackhole.deepseek_v41_flash.tt.rope_compact import CompactRope
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP
from models.demos.blackhole.deepseek_v41_flash.tt.spec_paged import SpecPagedCompressedAttention
from ttnn import _ttnn

K = int(os.environ.get("DECFUSE_K", "32"))
REPS = int(os.environ.get("DECFUSE_REPS", "20"))
ONLY = os.environ.get("DECFUSE_ONLY", "swiglu,step_state").split(",")
SS_CORES = [int(c) for c in os.environ.get("DECFUSE_SS_CORES", "32,64").split(",")]
OUT = os.environ.get("DECFUSE_OUT", "")
P_MAX = 1048832  # rel8 DSV41_SPEC_MAX_CTX: max_pos of the step-state tables
DIM, IC, LIMIT = 5120, 288, 10.0
RES = {"swiglu": [], "step_state": [], "owner_cmp": [], "key_chain": [], "engram_gate": []}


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
    act_b = [
        ttnn.UnaryWithParam(ttnn.UnaryOpType.MINIMUM, LIMIT),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.MAXIMUM, -LIMIT),
    ]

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
            x.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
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
            torch.randn(1, 1, T, DIM, generator=g).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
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
            T=T,
            glue_bitexact=ok,
            glue_detail=why,
            fused_repeat_equal=ok2,
            cache_entries_first=n1 - n0,
            cache_entries_second=n2 - n1,
            forward_bitexact=okf,
            forward_detail=whyf,
            replay_equal=okr and okr_s and okF,
            glue_stock_us=round(t_s * 1e3, 2),
            glue_fused_us=round(t_f * 1e3, 2),
            glue_programs=(p_s, p_f),
            fwd_stock_us=round(tF_s * 1e3, 2),
            fwd_fused_us=round(tF_f * 1e3, 2),
            fwd_programs=(pF_s, pF_f),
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
            pos,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
    ctrl = torch.zeros(T, 32, dtype=torch.int32)
    ctrl[:, 0] = 7
    ctrl[:, 1] = pos
    c = ttnn.from_torch(
        ctrl,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    return ttnn.reshape(ttnn.slice(c, [0, 1], [T, 2]), [T])


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_step_state_one_chip(mesh_device):
    if "step_state" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    md = mesh_device
    os.environ.setdefault(
        "DSV41_ROPE_FULL_FUSE", "1"
    )  # the rel8 production stock path (rope_full for the rows-layout W=512 tables)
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
                ratio=ratio,
                T=T,
                pos_mode=mode,
                pos_layout=layout,
                keys=len(keys),
                bitexact=exact,
                diffs={k: v[1] for k, v in detail.items() if not v[0]},
                repeat_equal=rep_eq,
                cache_growth_second=n1 - n0,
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


# ---------------------------------------------------------------------------------------------------------------------------------
# owner_cmp / key_chain / Engram gate
OC_SHAPES = [
    (1, 4),
    (1, 6),
    (2, 4),
    (2, 6),
    (4, 4),
    (4, 6),
]  # (users per mesh row, rows per user): B = 4 / 8 / 16 x k = 3 / 5
KC_ROWS = [4, 6, 8, 12, 16, 24]
EG_SHAPES = [(t, 32) for t in (4, 6, 8, 12, 16, 24)] + [(16, 20), (16, 40)]
EPS_ATT = 1e-20  # attention.py / indexer.set_key_weights


def _up(md, t, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


def _num(stock, fused, ref):
    """stock vs fused (bits, PCC) and each one's max abs vs the float64 reference."""
    a, b = _down(stock), _down(fused)
    nd = int((_bits(a) != _bits(b)).sum().item())
    x, y = a.double().reshape(-1), b.double().reshape(-1)
    xc, yc = x - x.mean(), y - y.mean()
    pcc = float((xc * yc).sum() / (xc.norm() * yc.norm() + 1e-300))
    r = ref.double().reshape(-1)
    return dict(
        bitexact=nd == 0,
        ndiff=nd,
        n=a.numel(),
        max_abs=float((x - y).abs().max()),
        pcc=round(pcc, 8),
        stock_err=float((x - r).abs().max()),
        fused_err=float((y - r).abs().max()),
    )


def _rope_tabs(g, T, W):
    """[T, W] C / S rows: cos / sin of random angles on the last 64 dims (adjacent pairs share an angle), C = 1 and S = 0 elsewhere."""
    ang = torch.rand(T, 32, generator=g) * 6.283
    C, S = torch.ones(T, W), torch.zeros(T, W)
    C[:, W - 64 :] = torch.cos(ang).repeat_interleave(2, dim=-1)
    S[:, W - 64 :] = torch.sin(ang).repeat_interleave(2, dim=-1)
    return C.to(torch.bfloat16), S.to(torch.bfloat16)


def _set(**flags):
    for k, v in flags.items():
        os.environ[k] = str(v)


def _oc_obj(md, U, n, cs, prev, gamma, Pf):
    """the owner layer's compressor with only what ``_compress_keep_pre`` reads; the CP linear returns ``cs``."""
    o = object.__new__(SpecPagedCompressedAttention)
    o.mesh_device, o.U, o.n, o.T, o.ratio, o.eps = md, U, n, U * n, 2, EPS_ATT
    o.prev_cs, o.c_norm, o.c_wcat, o.Pf = prev, gamma, None, Pf
    o.ckc = ttnn.init_device_compute_kernel_config(
        md.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    o._proj = {"SW": ATT._proj_kwargs("SW", 512, 512)}
    lin = type(o)._lin
    o._lin = lambda x, w, name, **kw: cs if name == "CP" else lin(o, x, w, name, **kw)
    return o


def _oc_ref(cs, prev, gamma, C, S, Pf, U, n):
    T = U * n
    cs, prev = cs.double().reshape(T, 1024), prev.double().reshape(U, 1024)
    a = torch.empty_like(cs)
    for u in range(U):
        a[u * n] = prev[u]
        a[u * n + 1 : (u + 1) * n] = cs[u * n : (u + 1) * n - 1]
    d = a - cs
    pooled = cs[:, :512] + d[:, :512] * torch.sigmoid(d[:, 512:])
    lat = pooled * torch.rsqrt((pooled * pooled).mean(-1, keepdim=True) + EPS_ATT) * gamma.double().reshape(1, 512)
    out = lat * C.double() + (lat @ Pf.double()) * S.double()
    return lat.reshape(1, 1, T, 512), out.reshape(1, 1, T, 512)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_owner_cmp_one_chip(mesh_device):
    if "owner_cmp" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    md = mesh_device
    _set(DSV41_CMP_FUSE=1, DSV41_SPEC_COMMIT_GATHER=1)  # the production branch the fusion sits in
    ok_all = True
    for U, n in OC_SHAPES:
        T = U * n
        g = torch.Generator().manual_seed(1000 + T)
        cs = torch.randn(1, 1, T, 1024, generator=g)
        prev = torch.randn(1, 1, U, 1024, generator=g)
        prev[0, 0, 0, :512], prev[0, 0, 0, 512:] = 0.0, -1e9  # user 0 at init_state: position 0 pools only itself
        gamma = (1.0 + 0.1 * torch.randn(1, 1, 1, 512, generator=g)).to(torch.bfloat16)
        C, S = _rope_tabs(g, T, 512)
        Pf = ATT.full_pair_swap().to(torch.bfloat16)
        ref_pre, ref_out = _oc_ref(cs, prev, gamma, C.float(), S.float(), Pf.float(), U, n)
        o = _oc_obj(
            md,
            U,
            n,
            _up(md, cs, ttnn.float32),
            _up(md, prev, ttnn.float32),
            _up(md, gamma, ttnn.bfloat16),
            _up(md, Pf.reshape(1, 1, 512, 512), ttnn.bfloat16),
        )
        st = {
            "Cg": _up(md, C.reshape(1, 1, T, 512), ttnn.bfloat16),
            "Sg": _up(md, S.reshape(1, 1, T, 512), ttnn.bfloat16),
        }

        def call():
            out = o._compress_keep_pre(None, st)
            return o._lat_pre, out

        arms = {"stock": (0, 0), "fused": (1, 0), "exact": (1, 1)}
        res, times = {}, {}
        for arm, (on, ex) in arms.items():
            _set(DSV41_FUSE_OWNER_CMP=on, DSV41_FUSE_OWNER_CMP_EXACT=ex)
            res[arm] = call()
            n0 = md.num_program_cache_entries()
            again = call()
            growth = md.num_program_cache_entries() - n0
            t, tr, tid, progs = _trace_time(md, call)
            rep = all(_same(x, y)[0] for x, y in zip(tr, res[arm])) and all(
                _same(x, y)[0] for x, y in zip(again, res[arm])
            )
            ttnn.release_trace(md, tid)
            times[arm] = dict(us=round(t * 1e3, 2), programs=progs, cache_growth_second=growth, replay_equal=rep)
        _set(DSV41_FUSE_OWNER_CMP=0, DSV41_FUSE_OWNER_CMP_EXACT=0)
        row = dict(U=U, n=n, T=T, times=times)
        for arm in ("fused", "exact"):
            row[arm] = dict(
                lat_pre=_num(res["stock"][0], res[arm][0], ref_pre), out=_num(res["stock"][1], res[arm][1], ref_out)
            )
        RES["owner_cmp"].append(row)
        _log("DECFUSE_OWNER_CMP " + json.dumps(row))
        ok_all &= row["exact"]["lat_pre"]["bitexact"] and row["exact"]["out"]["bitexact"]
        ok_all &= all(v["replay_equal"] and v["cache_growth_second"] == 0 for v in times.values())
        ok_all &= times["fused"]["programs"] == 1 and times["exact"]["programs"] == 1
    if OUT:
        json.dump(RES["owner_cmp"], open(OUT + ".owner_cmp.json", "w"), indent=1)
    assert ok_all


def _kc_stock(lat, wk, gam, iC, iS, P, ckc):  # spec_paged.py SpecIndexer.append_key_block, flag off
    k = ttnn.linear(lat, wk, compute_kernel_config=ckc)
    k = ttnn.rms_norm(ttnn.typecast(k, ttnn.bfloat16), weight=gam, epsilon=EPS_ATT)
    return ttnn.addcmul(ttnn.multiply(k, iC), ttnn.matmul(k, P, compute_kernel_config=ckc), iS)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_key_chain_one_chip(mesh_device):
    if "key_chain" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    md = mesh_device
    ckc = ttnn.init_device_compute_kernel_config(
        md.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )  # indexer.py
    ok_all = True
    for R in KC_ROWS:
        g = torch.Generator().manual_seed(2000 + R)
        lat = torch.randn(1, 1, R, 512, generator=g).to(torch.bfloat16)
        wk = (torch.randn(512, 128, generator=g) * 512**-0.5).to(torch.bfloat16)
        gam = (1.0 + 0.1 * torch.randn(1, 1, 1, 128, generator=g)).to(torch.bfloat16)
        C, S = _rope_tabs(g, R, 128)
        P = _pair_swap_matrix().to(torch.bfloat16)
        k = lat.double().reshape(R, 512) @ wk.double()
        kn = k * torch.rsqrt((k * k).mean(-1, keepdim=True) + EPS_ATT) * gam.double().reshape(1, 128)
        ref = (kn * C.double() + (kn @ P.double()) * S.double()).reshape(1, 1, R, 128)
        t_lat, t_wk, t_gam = (
            _up(md, lat, ttnn.bfloat16),
            _up(md, wk.reshape(1, 1, 512, 128), ttnn.bfloat16),
            _up(md, gam, ttnn.bfloat16),
        )
        t_C, t_S = _up(md, C.reshape(1, 1, R, 128), ttnn.bfloat16), _up(md, S.reshape(1, 1, R, 128), ttnn.bfloat16)
        t_P = _up(md, P.reshape(1, 1, 128, 128), ttnn.bfloat16)
        fns = {
            "stock": lambda: _kc_stock(t_lat, t_wk, t_gam, t_C, t_S, t_P, ckc),
            "fused": lambda: FKC.key_chain(t_lat, t_wk, t_gam, t_C, t_S, t_P, EPS_ATT),
            "exact": lambda: FKC.key_chain(t_lat, t_wk, t_gam, t_C, t_S, t_P, EPS_ATT),
        }
        res, times = {}, {}
        for arm, fn in fns.items():
            _set(DSV41_FUSE_KEY_CHAIN=int(arm != "stock"), DSV41_FUSE_KEY_CHAIN_EXACT=int(arm == "exact"))
            res[arm] = fn()
            assert res[arm] is not None, f"key_chain declined R={R} ({arm})"
            n0 = md.num_program_cache_entries()
            again = fn()
            growth = md.num_program_cache_entries() - n0
            t, tr, tid, progs = _trace_time(md, fn)
            rep = _same(tr, res[arm])[0] and _same(again, res[arm])[0]
            ttnn.release_trace(md, tid)
            times[arm] = dict(us=round(t * 1e3, 2), programs=progs, cache_growth_second=growth, replay_equal=rep)
        _set(DSV41_FUSE_KEY_CHAIN=0, DSV41_FUSE_KEY_CHAIN_EXACT=0)
        row = dict(
            R=R, times=times, fused=_num(res["stock"], res["fused"], ref), exact=_num(res["stock"], res["exact"], ref)
        )
        RES["key_chain"].append(row)
        _log("DECFUSE_KEY_CHAIN " + json.dumps(row))
        ok_all &= row["exact"]["bitexact"] and all(
            v["replay_equal"] and v["cache_growth_second"] == 0 for v in times.values()
        )
    if OUT:
        json.dump(RES["key_chain"], open(OUT + ".key_chain.json", "w"), indent=1)
    assert ok_all


def _eng(md, g):
    """a DSV41DeviceEngram with only the constants ``_gate_matmul`` and the fused gate read (random q * k weights)."""
    e = object.__new__(DSV41DeviceEngram)
    e.md, e.hc, e.dim, e.eps, e.mesh_config = md, 4, 5120, 1e-6, None
    qk = (1.0 + 0.1 * torch.randn(4, 5120, generator=g)) * (1.0 + 0.1 * torch.randn(4, 5120, generator=g))
    e._w_scaled_torch = (qk * 5120**-0.5).float()
    e._w_rows, e._rep = {}, ttnn.ReplicateTensorToMesh(md)
    e.ckc_norm = ttnn.init_device_compute_kernel_config(
        md.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    e._ones_col = _up(md, torch.ones(1, 1, 5120, 1), ttnn.float32)
    return e


def _eg_ref(e, x, kv):
    T, D = x.shape[0], 5120
    x = x.double().reshape(T, 4, D)
    kv = kv.double().reshape(T, 5 * D)
    key, val = kv[:, : 4 * D].reshape(T, 4, D), kv[:, 4 * D :].reshape(T, 1, D)
    w = e._w_scaled_torch.double().reshape(1, 4, D)
    a, b = (x * x).sum(-1, keepdim=True), (key * key).sum(-1, keepdim=True)
    c = (x * w * key).sum(-1, keepdim=True)
    dot = c * torch.rsqrt(a / D + e.eps) * torch.rsqrt(b / D + e.eps)
    gate = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp(min=1e-6)))
    return (x + gate * val).reshape(T, 1, 4, D)


def _egx_stages(e, x, kv):
    """where the exact form departs from the stock chain: its stacked products, the row sums of its stacked matmul (and of the
    stock matmul on its products), each vs the stock intermediates (ndiff of the R valid rows / column 0)."""
    T, D, R = int(x.shape[0]), 5120, 4 * int(x.shape[0])
    nrt = (T + 7) // 8
    U, UT = ttnn.UnaryWithParam, ttnn.UnaryOpType
    kvr = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
    key = ttnn.typecast(
        ttnn.to_layout(ttnn.reshape(kvr[:, :, :, : 4 * D], [1, 1, R, D]), ttnn.TILE_LAYOUT), ttnn.float32
    )
    xr = ttnn.reshape(x, [1, 1, R, D])
    w = e._weight_rows(T)
    mm = lambda t: ttnn.matmul(
        t, e._ones_col, compute_kernel_config=e.ckc_norm, dtype=ttnn.float32, core_grid=ttnn.CoreGrid(y=2, x=8)
    )
    prods = [ttnn.multiply(xr, xr), ttnn.multiply(key, key), ttnn.multiply(ttnn.multiply(xr, w), key)]
    sums = [mm(t) for t in prods]
    p = _down(e._egx_p[T]).reshape(3, 32 * nrt, D)
    sx = _down(mm(e._egx_p[T])).reshape(3, 32 * nrt, 1)
    out = {}
    for k, name in enumerate(("xx", "kk", "xwk")):
        sp, ss = _down(prods[k]).reshape(R, D), _down(sums[k]).reshape(R, 1)
        out[name] = dict(
            prod_ndiff=int((_bits(sp) != _bits(p[k, :R])).sum()),
            sum_ndiff=int((_bits(ss) != _bits(sx[k, :R])).sum()),
            sum_maxabs=float((ss.double() - sx[k, :R].double()).abs().max()),
        )
    return out


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_engram_gate_one_chip(mesh_device):
    if "engram_gate" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    md = mesh_device
    g = torch.Generator().manual_seed(3000)
    e = _eng(md, g)
    ok_all = True
    arms = os.environ.get("DECFUSE_EG_ARMS", "fused,exact").split(",")
    for T, nc in EG_SHAPES:
        x = torch.randn(T, 1, 4, 5120, generator=g)
        kv = torch.randn(1, 1, T, 5 * 5120, generator=g).to(torch.bfloat16)
        if nc != 32 and "fused" not in arms:
            continue
        ref = _eg_ref(e, x, kv.float())
        t_x, t_kv = _up(md, x, ttnn.float32), _up(md, kv, ttnn.bfloat16)
        _set(DSV41_FUSE_ENGRAM_GATE_CORES=nc)
        stock = e._gate_matmul(t_x, t_kv)
        t_s, tr_s, tid_s, p_s = _trace_time(md, lambda: e._gate_matmul(t_x, t_kv))
        rep_s = _same(tr_s, stock)[0]
        ttnn.release_trace(md, tid_s)
        row = dict(T=T, nc=nc, stock_us=round(t_s * 1e3, 2), stock_programs=p_s, stock_replay_equal=rep_s)
        ok = rep_s
        # fused: the one-program form (DSV41_FUSE_ENGRAM_GATE=1); exact: the bit-exact three-program form (=2, NC 32 only)
        forms = [("fused", FEG.gate)] if "fused" in arms else []
        if "exact" in arms and nc == 32:
            forms.append(("exact", FEG.gate_exact))
        if "exact_split" in arms and nc == 32:
            forms.append(("exact_split", FEG.gate_exact))
        # spread[N]: the exact form's custom programs over the grid (DSV41_EGX_SPREAD=1), at most N cores (N omitted: the grid)
        forms += [(a, FEG.gate_exact) for a in arms if a.startswith("spread") and nc == 32]
        for name, fn in forms:
            _set(DSV41_EGX_SPLIT_MM=int(name == "exact_split"), DSV41_EGX_SPREAD=int(name.startswith("spread")))
            _set(DSV41_EGX_SPREAD_CORES=int(name[6:] or 0) if name.startswith("spread") else 0)
            for key in ("_eg_out", "_egx_p", "_egx_out"):  # fresh zero buffers: a form that writes nothing cannot pass
                e.__dict__.pop(key, None)
            res = fn(e, t_x, t_kv)
            assert res is not None, f"Engram gate ({name}) declined T={T} nc={nc}"
            n0 = md.num_program_cache_entries()
            res2 = fn(e, t_x, t_kv)
            growth = md.num_program_cache_entries() - n0
            same_buf = res2.buffer_address() == res.buffer_address()
            pad = ttnn.get_device_tensors(res2)[0].cpu().to_torch_with_padded_shape().reshape(T, 32, 5120)
            pad_zero = bool((pad[:, 4:, :] == 0).all()) and not bool(torch.signbit(pad[:, 4:, :]).any())
            t_f, tr_f, tid_f, p_f = _trace_time(md, lambda: fn(e, t_x, t_kv))
            rep = _same(tr_f, res)[0]
            ttnn.release_trace(md, tid_f)
            num = _num(stock, res, ref)
            row[name] = dict(
                num=num,
                pad_zero=pad_zero,
                persistent_reuse=same_buf,
                cache_growth_second=growth,
                replay_equal=rep,
                us=round(t_f * 1e3, 2),
                programs=p_f,
            )
            ok &= pad_zero and same_buf and growth == 0 and rep
            if name.startswith(("exact", "spread")):
                ok &= num["bitexact"]
                if not num["bitexact"]:
                    row[name]["stages"] = _egx_stages(e, t_x, t_kv)
            elif nc == 32:  # INTEGRATION_oc_eg_kc.md accuracy gate, G1 step (NC 32: the served core count)
                ok &= num["pcc"] >= 0.9999 and num["max_abs"] <= 2e-3 and num["fused_err"] <= 1.25 * num["stock_err"]
        if T in e.__dict__.get(
            "_egx_p", {}
        ):  # the exact forms' stock row-sum matmul alone (the rest of their time is the two custom programs)
            mm = lambda: ttnn.matmul(
                e._egx_p[T],
                e._ones_col,
                compute_kernel_config=e.ckc_norm,
                dtype=ttnn.float32,
                core_grid=ttnn.CoreGrid(y=2, x=8),
            )
            t_m, _, tid_m, _ = _trace_time(md, mm)
            ttnn.release_trace(md, tid_m)
            row["exact_mm_us"] = round(t_m * 1e3, 2)
        RES["engram_gate"].append(row)
        _log("DECFUSE_ENGRAM_GATE " + json.dumps(row))
        ok_all &= ok
    os.environ.pop("DSV41_FUSE_ENGRAM_GATE_CORES", None)
    for k in ("DSV41_EGX_SPLIT_MM", "DSV41_EGX_SPREAD", "DSV41_EGX_SPREAD_CORES"):
        os.environ.pop(k, None)
    if OUT:
        json.dump(RES["engram_gate"], open(OUT + ".engram_gate.json", "w"), indent=1)
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_engram_gate_profile(mesh_device):
    """per-program device time of the Engram gate forms (run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 and
    TT_METAL_PROFILER_DIR): for each T in DECFUSE_EGP_T and form in DECFUSE_EGP_FORMS (stock, exact, spread), a trace of 4 calls
    replayed DECFUSE_EGP_REPS times, the profiler read after each replay, and the C++ digest copied to <DECFUSE_OUT>.egp_T<T>_<form>.csv.
    """
    if "engram_gate_prof" not in ONLY:
        pytest.skip("DECFUSE_ONLY")
    import shutil

    prof = os.environ.get("TT_METAL_PROFILER_DIR", "")
    md = mesh_device
    g = torch.Generator().manual_seed(3000)
    e = _eng(md, g)
    reps = int(os.environ.get("DECFUSE_EGP_REPS", "3"))
    for T in [int(t) for t in os.environ.get("DECFUSE_EGP_T", "8,24").split(",")]:
        x = torch.randn(T, 1, 4, 5120, generator=g)
        kv = torch.randn(1, 1, T, 5 * 5120, generator=g).to(torch.bfloat16)
        t_x, t_kv = _up(md, x, ttnn.float32), _up(md, kv, ttnn.bfloat16)
        for form in os.environ.get("DECFUSE_EGP_FORMS", "stock,exact").split(","):
            _set(DSV41_EGX_SPREAD=int(form == "spread"), DSV41_FUSE_ENGRAM_GATE_CORES=32)
            fn = (lambda: e._gate_matmul(t_x, t_kv)) if form == "stock" else (lambda: FEG.gate_exact(e, t_x, t_kv))
            fn()
            ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)  # drop everything before the capture
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            for _ in range(4):
                fn()
            ttnn.end_trace_capture(md, tid, cq_id=0)
            for _ in range(reps):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                ttnn.ReadDeviceProfiler(md)
            ttnn.release_trace(md, tid)
            src = os.path.join(prof, ".logs", "cpp_device_perf_report.csv")
            if OUT and os.path.exists(src):
                shutil.copy(src, f"{OUT}.egp_T{T}_{form}.csv")
            _log(f"DECFUSE_EGP T={T} {form} trace {tid} x{reps}")
    for k in ("DSV41_EGX_SPREAD", "DSV41_FUSE_ENGRAM_GATE_CORES"):
        os.environ.pop(k, None)
