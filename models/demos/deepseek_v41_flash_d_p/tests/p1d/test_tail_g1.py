# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph3 G1 (track tail): P's layers 21-22 on rel7's dense shards (DS41_DENSE_SRC=rel7: wq_b / wo_a / wo_b as rel7 holds them,
P's TP projection path on the own-rows model, the zero-head wo_a adapter) vs the same layers on P's own weights (ATTN_SP32_PROJ:
replicated, the chip's own rows), one model, the same inputs.

The rel7 shards are built here exactly as rel7 builds them (tt/p_tail.dense_host = DSV41Attention.__init__'s transform, uploaded
bfloat8_b, column-sharded: tt/p_tail.upload_dense) from the checkpoint; P's model is built with DENSE_SRC=rel7 for TAILG1_REL (default
21,22) through the provider (tt/weight_source.py), so the load path under test is the real one. The reference modules (P's own sp32
TtSparseAttention of the same layers) are built after it and swapped in for run A (the block's attention step reads the module at call
time); everything else (layer 20, the MoE, norms, mHC, state) is the same objects.

Runs (DECODER_SKIP=off: every layer on every chunk; TAILG1_NTOK tokens, default two chunks with a partial last one, random ids, the
embedding as layer 20's input):
  B  rel7 shards (the TP path)          A  P's own weights (sp32)
Checks: PCC of every rel7 layer's output boundary (4 streams + pre, rows < the chunk's end) A vs B per chunk >= TAILG1_PCC (0.999);
latency: synced wall ms of each layer (median of TAILG1_REPS (3) runs of the second chunk after a warm-up, steady_state), A and B.
TAILG1_MODE=mock (simulated Galaxy): run B then A once (every program built and enqueued), no checks.
Out: TAILG1_OUT/tail_g1_<id>.json + 'TAILG1_RESULT' lines.
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch
from loguru import logger

from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec

S = spec()
pytestmark = device_timeout(S)

LAYERS = [int(v) for v in os.environ.get("TAILG1_LAYERS", "20,21,22").split(",")]
REL = [int(v) for v in os.environ.get("TAILG1_REL", "21,22").split(",")]
MODE = os.environ.get("TAILG1_MODE", "device")
OUT = os.environ.get("TAILG1_OUT", "/tmp")
REPS = int(os.environ.get("TAILG1_REPS", "3"))
PCC_MIN = float(os.environ.get("TAILG1_PCC", "0.999"))
PAD_ID = 0xFFFFFFFF
# pone T-tp: TP-path variants of the rel7 arm, each A/B'd in the same process after the base runs: "name=SETTING:val+SETTING:val,..."
# (e.g. "q=TP_Q_CHAIN:on,out8=TP_OUT_CHAIN:bfp8,k0=TP_WO_A_K0:on"); each: its layer outputs bit-equal to the base rel7 arm's
# (logged), PCC vs own >= TAILG1_PCC (gated), ms/layer; an op error is recorded, not raised (the base result stands)
VARIANTS = [v for v in os.environ.get("TAILG1_TP_VARIANTS", "").split(",") if v.strip()]


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-300))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("DS41_DECODER_SKIP", "off")
    monkeypatch.setenv("DS41_DENSE_SRC", "rel7")
    monkeypatch.setenv("DS41_DENSE_SRC_LAYERS", ",".join(map(str, REL)))


@mesh_parametrize
def test_tail_g1(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
    from models.demos.common.bringup.reference.golden import hf_path
    from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint
    from models.demos.deepseek_v41_flash_d_p.tt import weight_source as WS
    from models.demos.deepseek_v41_flash_d_p.tt.attention import attention_weights
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings
    from models.demos.deepseek_v41_flash_d_p.tt.sparse_attention import TtSparseAttention

    chunk = int(S.get("target.chunk"))
    ntok = int(os.environ.get("TAILG1_NTOK", str(2 * chunk - 1000)))
    starts = list(range(0, ntok, chunk))
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("TAILG1_ART"):
        paths["art"] = os.environ["TAILG1_ART"]
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), (len(starts) + 1) * chunk)
    rid = f"L{'-'.join(map(str, LAYERS))}-rel{'-'.join(map(str, REL))}-{chunk}-n{ntok}-{MODE}"
    res = dict(
        id=rid, layers=LAYERS, rel=REL, chunk=chunk, ntok=ntok, mode=MODE, fabric=os.environ.get("BRINGUP_FABRIC")
    )
    os.makedirs(OUT, exist_ok=True)

    # ---- rel7's dense shards of the REL layers, as rel7 builds them (before P: the provider is asked at P's load)
    t0 = time.time()
    ck = Checkpoint(hf_path(S))
    shards = {}
    for L in REL:
        p = f"layers.{L}.attn."
        host = PT.dense_host(
            ck.weight(p + "wq_b.weight", torch.float32),
            ck.weight(p + "wo_a.weight", torch.float32),
            ck.weight(p + "wo_b.weight", torch.float32),
        )
        shards[L] = PT.upload_dense(mesh_device, *host)
        res.setdefault("rel7_shapes", {})[L] = [list(map(int, t.shape)) for t in shards[L]]
    # rel7's top-of-L1 floor simulated (wire r3, 12-03): TAILG1_L1_FLOOR bytes a core held at the top of L1 for the whole test (default
    # 131072 > the ~91 KiB rel7 + P held at wire's crash [C]; 0 = off)
    floor = PT.l1_floor(mesh_device, int(os.environ.get("TAILG1_L1_FLOOR", "131072")))
    res["l1_floor_bytes"] = int(os.environ.get("TAILG1_L1_FLOOR", "131072"))
    prev = WS.install(PT.Rel7Weights(standalone=shards))
    try:
        settings.thaw()
        model = S.hooks().device_model(mesh_device, S, LAYERS, lm_head=False)
    finally:
        WS.install(prev)
    res["load_s"] = round(time.time() - t0, 1)
    rel_att = {L: model.blocks[L].attention for L in REL}
    for L, a in rel_att.items():
        assert a.ext is not None and not a.sp32 and a.lead == 512 and a.keep_rows, (L, a.sp32, a.lead)
    # ---- P's own modules of the same layers (the reference), built after the model (own weights, sp32)
    monkeypatch.setenv("DS41_DENSE_SRC", "own")
    settings.refresh()
    cfg = model.cfg
    own_att = {}
    for L in REL:
        o = TtSparseAttention(
            mesh_device,
            cfg,
            attention_weights(model.ck, L),
            model.rope(cfg.ratio(L)),
            model.tables,
            model.sparse_tables(),
        )
        assert o.sp32 and o.ext is None
        o.keep_rows, o.q_prescaled = rel_att[L].keep_rows, rel_att[L].q_prescaled
        own_att[L] = o
    logger.info(f"TAILG1 {rid}: loaded in {res['load_s']} s (P layers {LAYERS}, rel7 dense {REL})")

    # ---- ROPE_SRC=rel7's consumer (SharedRopeTable): its rows == P's own RopeTable rows, bit for bit (TAILG1_ROPE, default on)
    if os.environ.get("TAILG1_ROPE", "1") == "1":
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import rope_table
        from models.demos.deepseek_v41_flash_d_p.tt.kv import rope_freqs
        from models.demos.deepseek_v41_flash_d_p.tt.rope import RopeTable, SharedRopeTable, pair_table

        seq = int(S.data["target"]["seq"])
        rope_eq = {}
        for kind, probe in (("plain", 0), ("yarn", REL[0])):
            fr = rope_freqs(cfg, probe)
            own = RopeTable(mesh_device, fr, seq)
            c2, s2 = pair_table(rope_table(fr.float(), torch.arange(own.max_seq)))

            def up(t):
                return ttnn.from_torch(
                    t.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                )

            sh = SharedRopeTable(mesh_device, {"cos": up(c2), "sin": up(s2)}, seq)
            for start in [x for x in (0, chunk, 2 * chunk) if x + chunk <= seq]:
                for tp in (False, True):
                    a, b = own.rows(start, chunk, tp_split=tp), sh.rows(start, chunk, tp_split=tp)
                    if MODE != "mock":
                        rope_eq[f"{kind}@{start}{'/tp' if tp else ''}"] = all(
                            torch.equal(ttnn.to_torch(x), ttnn.to_torch(y))
                            for ta, tb in zip(a, b)
                            for x, y in zip(ttnn.get_device_tensors(ta), ttnn.get_device_tensors(tb))
                        )
                    own.free(*a)
                    sh.free(*b)
        res["rope_shared_bit_equal"] = rope_eq
        logger.info(f"TAILG1 {rid}: SharedRopeTable rows == RopeTable rows: {rope_eq}")
        assert MODE == "mock" or all(rope_eq.values()), rope_eq

    g = torch.Generator().manual_seed(2468)
    tokens = torch.randint(100, 120000, (ntok,), generator=g, dtype=torch.int64)

    def use(which):
        for L in REL:
            model.blocks[L].attention = rel_att[L] if which == "rel7" else own_att[L]

    def chunk_ids(lo):
        hi = min(lo + chunk, ntok)
        ids = torch.full((chunk,), PAD_ID, dtype=torch.int64)
        ids[: hi - lo] = tokens[lo:hi]
        return ids, hi

    def run(which, capture: bool):
        use(which)
        st = model.new_state(int(S.data["target"]["seq"]))
        outs = {}
        for lo in starts:
            ids, hi = chunk_ids(lo)
            st.note_tokens(ids, lo, hi)
            model.begin_chunk(ids, lo)
            h = model.embed(ids, lo)
            for i in LAYERS:
                h2 = model.layer(i, h, lo, st, end=hi)
                model.free(h)
                h = h2
                if capture and i in REL:
                    outs[(i, lo)] = model.to_host(h)[: hi - lo].float()
            model.free(h)
        model.sync()
        return outs, st

    def layer_ms(which, st):
        """synced wall of each layer on the last chunk (steady_state: the consecutive-chunk path), median of REPS after a warm-up"""
        use(which)
        lo = starts[-1]
        ids, hi = chunk_ids(lo)
        per = {i: [] for i in LAYERS}
        for rep in range(REPS + 1):
            model.steady_state(lo)
            model.begin_chunk(ids, lo)
            h = model.embed(ids, lo)
            model.sync()
            for i in LAYERS:
                t = time.perf_counter()
                h2 = model.layer(i, h, lo, st, end=hi)
                model.sync()
                if rep:
                    per[i].append((time.perf_counter() - t) * 1e3)
                model.free(h)
                h = h2
            model.free(h)
        model.sync()
        return {i: round(sorted(v)[len(v) // 2], 3) for i, v in per.items()}, {
            i: [round(x, 3) for x in v] for i, v in per.items()
        }

    if MODE == "mock":
        run("rel7", False)[1].free()
        run("own", False)[1].free()
        for spec_ in VARIANTS:  # (every variant's programs built and enqueued)
            sets = [kv.split(":", 1) for kv in spec_.partition("=")[2].split("+") if kv]
            for k, v in sets:
                monkeypatch.setenv(settings.env_name(k), v)
            settings.refresh()
            try:
                run("rel7", False)[1].free()
            finally:
                for k, _ in sets:
                    monkeypatch.delenv(settings.env_name(k), raising=False)
                settings.refresh()
        res["result"] = "BUILD_OK"
        logger.info(f"TAILG1_RESULT {rid}: BUILD_OK (mock: rel7-shard TP path + own sp32 path built and enqueued)")
        json.dump(res, open(os.path.join(OUT, f"tail_g1_{rid}.json"), "w"), indent=1)
        return
    out_b, st_b = run("rel7", True)
    ms_b, all_b = layer_ms("rel7", st_b)
    st_b.free()
    out_a, st_a = run("own", True)
    ms_a, all_a = layer_ms("own", st_a)
    st_a.free()
    pcc = {}
    ok = True
    for (L, lo), b in sorted(out_b.items()):
        a = out_a[(L, lo)]
        v = _pcc(a, b)
        streams = _pcc(a[:, : 4 * cfg.dim], b[:, : 4 * cfg.dim])
        pcc[f"L{L}@{lo}"] = dict(
            pcc=round(v, 6),
            streams=round(streams, 6),
            max_abs=float((a - b).abs().max()),
            finite=bool(torch.isfinite(b).all()),
        )
        ok &= v >= PCC_MIN and bool(torch.isfinite(b).all())
    var = {}
    for spec_ in VARIANTS:
        name, _, kvs = spec_.partition("=")
        sets = [kv.split(":", 1) for kv in kvs.split("+") if kv]
        rec = dict(settings={k: v for k, v in sets})
        try:
            for k, v in sets:
                monkeypatch.setenv(settings.env_name(k), v)
            settings.refresh()
            out_v, st_v = run("rel7", True)
            ms_v, all_v = layer_ms("rel7", st_v)
            st_v.free()
            rec.update(
                bit_equal_base={f"L{L}@{lo}": bool(torch.equal(out_v[(L, lo)], out_b[(L, lo)])) for (L, lo) in out_b},
                pcc_own={f"L{L}@{lo}": round(_pcc(out_a[(L, lo)], out_v[(L, lo)]), 6) for (L, lo) in out_b},
                ms=ms_v,
                ms_reps=all_v,
            )
            rec["ok"] = min(rec["pcc_own"].values()) >= PCC_MIN and all(
                bool(torch.isfinite(t).all()) for t in out_v.values()
            )
        except Exception as e:  # noqa: BLE001  (an unsupported op: recorded, the next variant runs)
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:400]}")
        finally:
            for k, _ in sets:
                monkeypatch.delenv(settings.env_name(k), raising=False)
            settings.refresh()
        var[name] = rec
        logger.info(f"TAILG1 {rid} variant {name}: {json.dumps(rec, default=str)}")
    res.update(pcc=pcc, ms_rel7=ms_b, ms_own=ms_a, ms_rel7_reps=all_b, ms_own_reps=all_a, ok=ok, pcc_min=PCC_MIN)
    res["variants"] = var
    res["result"] = "PASS" if ok else "FAIL"
    for k, v in pcc.items():
        logger.info(f"TAILG1 {rid} {k}: {v}")
    logger.info(f"TAILG1_RESULT {rid}: {res['result']} ms/layer rel7 {ms_b} own {ms_a} (synced, median of {REPS})")
    json.dump(res, open(os.path.join(OUT, f"tail_g1_{rid}.json"), "w"), indent=1)
    assert ok, pcc
