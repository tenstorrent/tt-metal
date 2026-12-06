# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Multi-user SP4 prefill -> B=32 lockstep decode (b6-prefill, serial users first).  Chips via ``chips.sh run`` (pair 0,1 --fabric 1d, or the ring).

``--mode equal``: U users of the SAME length n in lanes ``--lanes`` (e.g. 0,1,16,17 = both QSA pairs on the ring).  Oracle = prefill-by-decode of all U prompts in ONE
  eager pass (the other lanes feed 0; cached); SP4 = U serial ``prefill_forward(.., user=lane)`` into one decode state, then ``--follow`` teacher-forced decode steps of all
  lanes together.  Per user: contract (every lane's GDN / QSA / PLE / MTP-tap item vs the oracle), first token (+ top-4 margins, near-tie class), follow-ups, tap PCC.
``--mode gsm8k``: the 96 0-shot GSM8K questions of ``tests/perf/mtp/gsm8k_batches.py`` in batches of 32 lanes (dataset order, or ``--sorted`` by prompt length), hybrid
  hand-off of ``ttnn/prefill/lockstep.py`` (``--p auto`` = min prompt length of the batch, ``0`` = pure prefill-by-decode = the baseline harness, N), greedy to position
  ``--steps`` (345 = the baseline dumps).  Writes ``b6/integ/gsm_pf/<label>_b<i>.pt`` for ``gsm8k_compare.py``.

PAIR-MESH WARNING (k = 2): the greedy tail's ``vocab_starts`` are d * V/k (124160) but the LM-head shards are 62080 columns wide, so every device-1 token id the pair
model returns (all ids >= 124160) is 62080 ABOVE its column in the logit rows (``lane_margins`` / the oracle rows).  Never read pair greedy tokens against those rows
without ``row_index`` (``classify_rows`` does it); the old top-4 labels (``follow_class``) compare ids to row indices and call such flips REAL.  The 4-chip ring is exact.
Contract profile: 4 layers (pair) = ``ct.TOLERANCES`` (quality gate), all 40 layers = ``ct.TOLERANCES_RING40`` (non-regression tripwire).
``--traced`` (gsm8k): decode steps replay captured traces (``ModelOptions.use_trace``; each of the 17 A|P|B variants is run eagerly once, then captured, so the first batch pays the
  captures); the SP4 prefill stays eager.  ``--resume``: batches whose ``<label>_b<i>.pt`` already exists are skipped (dumps are written atomically).
``--v2`` (equal; WP0b, default off): the model is the PRODUCT MTP model ``MtpV2Model`` (``mtp_lanes``, ``--live`` B users in lanes 0..B-1 = ``users_of_pair`` B / 2 per QSA pair on the ring; SP4's ``SlotTable``
  has B lanes).  Oracle = the model's own forced-round prompt feed (``feed_prompts``, V2 has no plain step); SP4 = B serial prefills (the V2 hand-off: role-keyed GDN conv ring, PLE ring
  tensor); per user the contract (``contract.snapshot(v2=True)``) and, from EACH state, ONE V2 round with the same x / d / positions: y0 (and y1 where accepted) must be equal
  (``wp0b_gate.py``); the drafts are reported (the draft layer's prompt slots are empty after SP4: MTP-SP4 WP1-3).  Harness-only masks: the odd-n QSA ring row n % 4 (``wp0b_gate.mask_odd_tail_ring``);
  the non-owner zero check covers pair-0 lanes only (measured before any pair-1 user is prefilled).
``--force-accept`` (``--v2``): after the first pass, BOTH states run again with d := the first pass's oracle y0 (every user accepted by construction: the SP4 hand-off's x / d = first token / 0 forced
  reject never exercises the accepted path), two rounds (R0: x, d; R1: x = y1, d = d1, positions + 2, accept = the oracle's), y0 / y1 compared per round (``round_fa`` events): the 2-row advance and the commit
  after the SP4 hand-off.
``--tap-router`` (equal, eager only): logging-only router tap (``router_tap.py``) -> ``OUT/router_tap/<label>.pt``; re-runs the oracle (nothing is read from or written to the oracle cache).
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np  # noqa: E402
import sp4_run as sr  # noqa: E402  (REPO on sys.path, SIGTERM handler, helpers)
import torch  # noqa: E402
import wp0b_gate  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import contract as ct  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import lockstep, sp4_dev  # noqa: E402

CFG, LANES, OUT = sr.CFG, sr.LANE_USERS, sr.OUT
PF = OUT / "gsm_pf"


def lane_vec(per_lane: dict) -> torch.Tensor:
    t = torch.zeros(LANES, dtype=torch.int64)
    for lane, tok in per_lane.items():
        t[lane] = int(tok)
    return t


def lane_margins(model, io, lanes, rows: dict | None = None) -> dict:
    """``sr.lane_margin`` of several lanes from ONE head pass over the whole R_head tile.  ``rows`` (if given) receives each lane's full logit row [vocab] fp32."""
    lg = model.parts.head_logits(model.R_head)
    try:
        shards = [io.read(lg, d).float().reshape(-1, int(lg.shape[-1])) for d in range(io.k)]
    finally:
        ttnn.deallocate(lg)
    out = {}
    for lane in lanes:
        full = torch.cat([r[lane] for r in shards])
        if rows is not None:
            rows[lane] = full.clone()
        t = full.topk(4)
        out[lane] = dict(
            v=[round(float(x), 4) for x in t.values],
            ids=[int(i) for i in t.indices],
            gap=round(float(t.values[0] - t.values[1]), 4),
        )
    return out


def row_index(tok: int, width: int, vocab: int, k: int) -> int:
    """Index of the model's token ``tok`` in the concatenated logit row (``k`` shards of ``width // k`` columns).  The greedy tail returns ``d * vocab // k + local id``
    for device d, but the LM-head shard is 62080 columns wide: on the 4-chip ring both are 62080 (identity); on a PAIR mesh the tail's d * 124160 offset puts device-1 ids
    62080 above their row index (every pair token >= 124160 is such an id)."""
    vk, ws = vocab // k, width // k
    return (tok // vk) * ws + tok % vk


def classify_rows(own_toks, ref_toks, ref_rows, own_marg, own_rows, vocab: int, k: int) -> list:
    """Rank-free label per step: the ORACLE's logit of OUR token against the oracle's top-1 (``ref_rows`` [steps, vocab], the oracle's full rows).
    near_tie iff that gap <= ``sr.MARGIN_NEAR_TIE``, whatever the rank of our token; 'unseen' = a token outside the row (never a pass).  Also logged: our own
    top-1/top-2 gap and OUR logit of the oracle's token."""
    out = []
    for i, (ot, rt) in enumerate(zip(own_toks, ref_toks)):
        r, o = ref_rows[i].float(), own_rows[i].float()
        w = int(r.numel())
        io_, ir_ = row_index(ot, w, vocab, k), row_index(rt, w, vocab, k)
        if max(io_, ir_) >= w:
            out.append(dict(step=i, own=ot, ref=rt, cls="unseen", oracle_gap=None, own_gap12=own_marg[i]["gap"]))
            continue
        gap = float(r.max() - r[io_])
        out.append(dict(
            step=i, own=ot, ref=rt, oracle_logit_own_tok=round(float(r[io_]), 4), oracle_top1=round(float(r.max()), 4), oracle_gap=round(gap, 4),
            own_gap12=own_marg[i]["gap"], own_gap_ref_tok=round(float(o.max() - o[ir_]), 4),
            cls="same" if ot == rt else ("near_tie" if gap <= sr.MARGIN_NEAR_TIE else "REAL"),
        ))  # fmt: skip
    return out


def lane_taps(model, io, lanes) -> dict:
    """{lane: {device: R_head row [4, 2048] fp32}} of the current R_head tile."""
    full = {d: io.read(model.R_head, d).float().reshape(4, -1, 2048) for d in range(io.k)}
    return {lane: {d: full[d][:, lane].clone() for d in full} for lane in lanes}


def decode_steps(model, io, first: dict, steps: int, force: dict | None = None):
    """``steps`` decode steps of all lanes in ``first`` together (greedy, or teacher-forced with ``force[lane]`` tokens).  -> tokens, margins, taps, full logit rows [steps, vocab] bf16 per lane."""
    lanes = list(first)
    toks, marg, taps, rws = (
        {l: [] for l in lanes},
        {l: [] for l in lanes},
        {l: [] for l in lanes},
        {l: [] for l in lanes},
    )
    fed = dict(first)
    for s in range(steps):
        r = model.step(lane_vec(fed))
        rows = {}
        m, tp = lane_margins(model, io, lanes, rows), lane_taps(model, io, lanes)
        for l in lanes:
            toks[l].append(int(r.tokens[l]))
            marg[l].append(m[l])
            taps[l].append(tp[l][0])
            rws[l].append(rows[l].bfloat16())  # the head logits are bf16: lossless
        fed = {l: (force[l][s] if force is not None else toks[l][-1]) for l in lanes}
    return toks, marg, taps, {l: torch.stack(v) for l, v in rws.items()}


def build(a):
    chips = [int(c) for c in a.chips.split(",")]
    k = len(chips)
    layer_ids = list(range(CFG.num_hidden_layers)) if a.layer_ids == "all" else [int(x) for x in a.layer_ids.split(",")]
    ring = a.fabric == "ring"
    topo = ttnn.Topology.Ring if ring else ttnn.Topology.Linear
    if k > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if ring else ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, k), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small)
    ms = msl.MeshSlices(mesh, chips)
    ms.install()
    holder: dict = {}
    kw = dict(
        chip=chips[0], layer_ids=layer_ids,
        layer_factory=msl.layer_factory(ms, sp4_dev.sp4_layer_factory(mbd.default_layer_factory, chips, holder)),
        parts_factory=msl.parts_factory(ms, sp4_dev.sp4_parts_factory(mbd.default_parts_factory)),
        hooks=M.RingHooks(cluster_axis=1, topology=topo, reduce_memory_config=ttnn.DRAM_MEMORY_CONFIG),
        log=lambda s: print("  " + s, flush=True),
    )  # fmt: skip
    try:
        if (
            a.v2
        ):  # WP0b: the product MTP model on the ring (lanes B, draft layer with per-device slice weights); decode state eager (SP4 hand-off check)
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

            opts = M.ModelOptions(
                live=a.live, split_trace=True, use_trace=False, ring_devices=k, warm_calls=1, share_qsa_inputs=True, ple_mode="mmap", mtp_lanes=True, mesh_chips=tuple(chips),
            )  # fmt: skip
            model = MtpV2Model(mesh, CFG, a.root, options=opts, draft_factory=msl.draft_factory(ms), **kw)
        else:
            model = M.Qwen4Model(
                mesh, CFG, a.root, options=M.ModelOptions(split_trace=True, use_trace=a.traced, ring_devices=k, warm_calls=1, share_qsa_inputs=True, ple_mode="mmap"), **kw,
            )  # fmt: skip
    finally:
        ms.uninstall()
    io = sp4_dev.MeshIO(mesh, chips, ms.topology, topo)
    holder["io"] = io
    driver, ops, seams = sp4_dev.build_driver(model, io, a.chunk, lanes=a.live if a.v2 else LANES, g_offset=a.g_offset)
    return mesh, chips, model, io, driver


def run_equal(a, rec, model, io, driver, chips):
    lanes = [int(x) for x in a.lanes.split(",")]
    n, k, F = a.n, len(chips), a.follow
    prompts = [
        sr.prompt_tokens(n, a.seed + i, True) for i in range(len(lanes))
    ]  # distinct real-text prompts (paragraph rotation), all n tokens
    p3 = (
        gdn_p3.enabled()
    )  # the layer's own layout predicate (a shape test is ambiguous when the live lanes B = 8: [8, rows, ..] vs [rows = 8, 8, ..])

    def snap(lane):
        return ct.snapshot(model, lane, n, io.read, devices=k, qusers=16, p3=p3)

    cache = (
        Path(a.cache)
        / f"users_{a.chips.replace(',', '')}_L{a.layer_ids.replace(',', '-')}_n{n}_s{a.seed}_lanes{a.lanes.replace(',', '-')}_F{F}.pt"
    )
    tap = None
    if a.tap_router:  # decode-side rows exist only if the oracle runs now: never use (or overwrite) the cache
        import router_tap as rt

        assert not a.traced, "the router tap reads tensors mid-step: eager only"
        tap = rt.RouterTap(model, io, n, lanes)
        tap.install()
    orc = torch.load(cache, weights_only=False) if cache.exists() and not a.no_cache and tap is None else None
    if orc is not None and "follow_rows" in orc:
        rec(ev="oracle_cached", path=str(cache))
    else:  # (a cache without the full oracle logit rows is rebuilt)  # prefill by decode: all U lanes in one eager pass
        t0 = time.time()
        model.reset_state()
        io.sync()
        if tap is not None:
            tap.phase = "dec"
        for t in range(n):
            r = model.step(lane_vec({l: prompts[i][t] for i, l in enumerate(lanes)}))
        io.sync()
        if tap is not None:
            tap.phase = None
        first = {l: int(r.tokens[l]) for l in lanes}
        frows = {}
        orc = dict(
            first=first,
            first_m=lane_margins(model, io, lanes, frows),
            first_row={l: frows[l].bfloat16() for l in lanes},
            tap0=lane_taps(model, io, lanes),
            snaps={l: snap(l) for l in lanes},
        )
        orc["follow"], orc["follow_m"], orc["follow_taps"], orc["follow_rows"] = decode_steps(model, io, first, F)
        orc["secs"] = time.time() - t0
        if tap is None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(orc, cache)
        else:  # the eager oracle is bit-deterministic: its tokens must equal the cached one (if any)
            old = torch.load(cache, weights_only=False) if cache.exists() else None
            rec(ev="tap_oracle_check", cached=old is not None, same_first=None if old is None else old["first"] == first,
                same_follow=None if old is None else old.get("follow") == orc["follow"])  # fmt: skip
        rec(ev="oracle", secs=round(orc["secs"], 1), first=first)
    profile = ct.TOLERANCES_RING40 if len(model.layer_ids) == CFG.num_hidden_layers else ct.TOLERANCES
    rec(
        ev="contract_profile",
        name="ring40 (tripwire)" if profile is ct.TOLERANCES_RING40 else "pair4 (gate)",
        layers=len(model.layer_ids),
    )
    w = int(next(iter(orc["first_row"].values())).numel())
    rec(ev="vocab_map", row_width=w, vocab=CFG.vocab_size, k=k, token_offset_fix=(w != CFG.vocab_size),
        note="logit rows = k head shards of 62080 columns; " + ("identity token -> row index" if w == CFG.vocab_size else "*** pair mesh: the tail's vocab_starts (d * V/k) exceed the head shard width, device-1 token ids sit 62080 above their row index: mapped for the row lookup ***"))  # fmt: skip
    # SP4: U serial prefills into one decode state
    model.reset_state()
    io.sync()
    res, marg, taps, tp, frow = {}, {}, {}, {}, {}
    if tap is not None:
        tap.phase = "sp4"
    for i, l in enumerate(lanes):
        t0 = time.time()
        r = driver.prefill_forward(prompts[i].tolist(), f"u{l}", user=l)
        io.sync()
        rw = {}
        res[l], marg[l], taps[l] = r.first_token, lane_margins(model, io, [l], rw)[l], lane_taps(model, io, [l])[l]
        frow[l] = rw[l]
        rec(ev="prefill", lane=l, n=n, first=r.first_token, wall_s=round(time.time() - t0, 3), pos=int(model.pos))
    if tap is not None:
        tap.phase = None
        tap.save(OUT / "router_tap" / f"{a.label}.pt")
        tap.remove()
        rec(
            ev="router_tap_saved",
            path=str(OUT / "router_tap" / f"{a.label}.pt"),
            dec_layers=len(tap.dec),
            sp4_entries=len(tap.sp4),
        )
    snaps = {l: snap(l) for l in lanes}
    for l in lanes:  # R_head holds the LAST user's tile only: the per-user tap rows were read right after each prefill
        for d in range(k):
            snaps[l][f"r_head_tap@{d}"] = taps[l][d]
    if a.dump_snaps:
        keep = ("gdn_conv_ring", "gdn_state", "r_head_tap", "ple_ring", "qsa_index_ring")
        dd = OUT / "sp4snaps"
        dd.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                n=n,
                lanes=lanes,
                snaps={l: {k: v for k, v in sn.items() if ct._item(k) in keep} for l, sn in snaps.items()},
            ),
            dd / f"{a.label}.pt",
        )
        rec(ev="snaps_dumped", path=str(dd / f"{a.label}.pt"))
    nonown = (
        {}
    )  # BEFORE the follow decode: B=32 decode steps write every lane's pool slot on every chip, only the masked SP4 hand-off leaves non-owner chips at 0
    for l in lanes:
        fl = sp4_dev.qsa_own_flags(os.environ.get(sp4_dev.QSA_MASK_ENV, "auto"), chips, l // 16)
        nonown[l] = (
            ct.nonowner_max_abs(model, l, io.read, k, owners=lambda d, fl=fl: fl[d] > 0.5) if fl is not None else {}
        )
    toks, fmarg, ftaps, frows = decode_steps(model, io, orc["first"], F, force={l: orc["follow"][l] for l in lanes})
    ok = True
    for l in lanes:
        na = nonown[l]
        rep = ct.compare(snaps[l], orc["snaps"][l], profile)
        summ = ct.summary(rep)
        cls1 = sr.classify_flips([marg[l]], [orc["first_m"][l]], [res[l]], [orc["first"][l]])[0]
        cls = sr.classify_flips(fmarg[l], orc["follow_m"][l], toks[l], orc["follow"][l])
        pcc = [round(ct.pcc(x, y), 6) for x, y in zip(ftaps[l], orc["follow_taps"][l])]
        new1 = classify_rows(
            [res[l]],
            [orc["first"][l]],
            orc["first_row"][l].unsqueeze(0),
            [marg[l]],
            frow[l].unsqueeze(0),
            CFG.vocab_size,
            k,
        )[0]
        steps = classify_rows(toks[l], orc["follow"][l], orc["follow_rows"][l], fmarg[l], frows[l], CFG.vocab_size, k)
        cls_new = [x["cls"] for x in steps]
        # gate: no REAL by the rank-free oracle-logit rule (the old one-sided top-4 labels are kept in the record), contract ok, non-owner QSA slots untouched
        ok &= (
            new1["cls"] in ("same", "near_tie")
            and all(c in ("same", "near_tie") for c in cls_new)
            and bool(summ["ok"])
            and all(v == 0.0 for v in na.values())
        )
        rec(ev="user", first_new=new1, first_class_new=new1["cls"], follow_steps=steps, follow_class_new=cls_new, lane=l, n=n, first=res[l], first_oracle=orc["first"][l], first_class=cls1, first_margin=marg[l], first_margin_oracle=orc["first_m"][l],
            follow=toks[l], follow_oracle=orc["follow"][l], follow_class=cls, tap_pcc=pcc,
            tap0_pcc=round(ct.pcc(taps[l][0], orc["tap0"][l][0]), 6), contract_ok=summ["ok"], kinds=summ["kinds"],
            gdn_skew=ct.gain_skew(rep, "gdn_state"), nonowner_ok=all(v == 0.0 for v in na.values()))  # fmt: skip
    for l in lanes:
        driver.release(f"u{l}")
    return ok


def run_equal_v2(a, rec, model, io, driver, chips):
    """WP0b (``--v2``): SP4 prefill of ``--live`` B users into the ``MtpV2Model`` state vs the model's own forced-round prompt feed (the oracle; V2 has no plain step).
    Per user: the contract (``snapshot(v2=True)``, QSA users per pair = B / 2), the first token, and ONE V2 round from EACH state with the oracle's x / d / positions n
    (``wp0b_gate.py``: y0, and y1 where accepted, must agree; the drafts are reported only)."""
    B, k, n = a.live, len(chips), a.n
    h, lanes, vocab = B // 2, list(range(B)), CFG.vocab_size
    prompts = [sr.prompt_tokens(n, a.seed + i, True) for i in range(B)]
    p3, pool = gdn_p3.enabled(), ct.qsa_pool_users(model, io.read)
    pos = np.full(B, n, dtype=np.int64)
    tl = [
        B + u if n % 2 == 0 else u for u in lanes
    ]  # R_head lane of user u after the prompt feed: even n = the d row of the last forced pair, odd n = the x row of the single tail round

    def snap(u):
        return ct.snapshot(model, u, n, io.read, devices=k, qusers=h, p3=p3, v2=True, pool_users=pool)

    def one_round(x, d, pos_=None, acc=None):
        """ONE V2 round (+ its commit, accept by the state's own y0 == d unless ``acc`` is given) from the current state at positions ``pos_`` (default n); the logit rows of all 2B lanes
        (x rows 0..B-1 -> y0, d rows B..2B-1 -> y1).  The PLE host contexts follow the commit as in ``generate_mtp`` (matters from the second round on).
        """
        pos_ = pos if pos_ is None else pos_
        ro, ctx_after = model.round(x, d, pos_)
        rows = {}
        marg = lane_margins(model, io, range(2 * B), rows)
        acc_ = (ro.y0 == d).numpy() if acc is None else np.asarray(acc, dtype=bool)
        model.commit(pos_, acc_)
        host = model.parts.ple_host if getattr(model, "uses_ple", False) else None
        if host is not None and ctx_after is not None:
            host.contexts[:B] = ctx_after[np.arange(B), 1 + acc_.astype(np.int64)]
        io.sync()
        return dict(
            acc=acc_.tolist(),
            y0=ro.y0.tolist(),
            y1=ro.y1.tolist(),
            d0=ro.d0.tolist(),
            d1=ro.d1.tolist(),
            marg=marg,
            rows={l: r.bfloat16() for l, r in rows.items()},
            secs=ro.wall_s,
        )

    def judge(x, d, ro, got):
        """The ``wp0b_gate.round_gate`` of one round from the oracle (``ro``) vs the SP4 state (``got``): y0 / y1 disagreements are labelled by the oracle's logit rows (``classify_rows``)."""
        cls0, cls1 = [], []
        for u in lanes:
            for cls, lane, key in ((cls0, u, "y0"), (cls1, B + u, "y1")):
                cls.append(classify_rows([got[key][u]], [ro[key][u]], ro["rows"][lane].unsqueeze(0), [got["marg"][lane]], got["rows"][lane].unsqueeze(0), vocab, k)[0]["cls"])  # fmt: skip
        return wp0b_gate.round_gate(list(map(int, x)), list(map(int, d)), ro, got, cls0, cls1)

    cache = (
        Path(a.cache) / f"v2users_{a.chips.replace(',', '')}_L{a.layer_ids.replace(',', '-')}_n{n}_s{a.seed}_B{B}.pt"
    )
    orc = torch.load(cache, weights_only=False) if cache.exists() and not a.no_cache else None
    if orc is not None:
        rec(ev="oracle_cached", path=str(cache))
    else:  # the forced-round prompt feed, the state's snapshots at the round boundary, then the oracle's round
        t0 = time.time()
        x, d, pos_o, pf_s = model.feed_prompts(prompts)
        io.sync()
        if not (pos_o == n).all():
            raise RuntimeError(f"feed_prompts ended at positions {pos_o.tolist()}, expected {n}")
        frows = {}
        fm, tp = lane_margins(model, io, tl, frows), lane_taps(model, io, tl)
        snaps = {}
        for u in lanes:
            snaps[u] = snap(u)
            for dv in range(k):  # the tap row of the lane the first token came from (the contract item reads lane u)
                snaps[u][f"r_head_tap@{dv}"] = tp[tl[u]][dv]
        rnd = one_round(x, d)
        orc = dict(
            x=x.tolist(), d=d.tolist(), first_m={u: fm[tl[u]] for u in lanes}, first_row={u: frows[tl[u]].bfloat16() for u in lanes},
            tap0={u: tp[tl[u]] for u in lanes}, snaps=snaps, round=rnd, prefill_s=pf_s, secs=time.time() - t0,
        )  # fmt: skip
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(orc, cache)
        rec(ev="oracle", secs=round(orc["secs"], 1), prefill_s=round(pf_s, 2), x=orc["x"], d=orc["d"], y0=rnd["y0"], accepted=[int(rnd["y0"][u]) == orc["d"][u] for u in lanes])  # fmt: skip
    profile = ct.TOLERANCES_RING40 if len(model.layer_ids) == CFG.num_hidden_layers else ct.TOLERANCES
    rec(
        ev="contract_profile",
        name="ring40 (tripwire)" if profile is ct.TOLERANCES_RING40 else "pair4 (gate)",
        layers=len(model.layer_ids),
    )
    # SP4: B serial prefills into one V2 state
    model.reset_state()
    io.sync()
    res, marg, taps, frow, nonown = {}, {}, {}, {}, {}
    for u in lanes:
        t0 = time.time()
        r = driver.prefill_forward(prompts[u].tolist(), f"u{u}", user=u)
        io.sync()
        rw = {}
        res[u], marg[u], taps[u] = r.first_token, lane_margins(model, io, [u], rw)[u], lane_taps(model, io, [u])[u]
        frow[u] = rw[u]
        rec(
            ev="prefill",
            lane=u,
            n=n,
            first=r.first_token,
            wall_s=round(time.time() - t0, 3),
            pos=getattr(model, "pos", None),
        )
        if (
            u == h - 1
        ):  # the last lane of pair 0: pair 1's chips must still be ALL zero (no pair-1 user has written its slots yet; afterwards slot j of pair 1's chips is that pair's own user j)
            for w in range(h):
                fl = sp4_dev.qsa_own_flags(os.environ.get(sp4_dev.QSA_MASK_ENV, "auto"), chips, w // h)
                nonown[w] = ct.nonowner_max_abs(model, w, io.read, k, qusers=h, owners=lambda dv, fl=fl: fl[dv] > 0.5, pool_users=pool) if fl is not None else {}  # fmt: skip
    snaps = {u: snap(u) for u in lanes}
    for u in lanes:  # R_head holds the LAST user's tile only: the per-user tap rows were read right after each prefill
        for dv in range(k):
            snaps[u][f"r_head_tap@{dv}"] = taps[u][dv]
    # nonown[u] (pair-0 lanes only, measured in the loop above): the masked hand-off leaves the other pair's chips at 0.  Pair-1 lanes: their slot j on pair 0's chips is pair 0's own user j, so
    # a zero check is meaningless there (the 08:56Z WP0b report counted that as a failure: known harness bug); their masking is covered by the pair-0 lanes' owner contract (a pair-1
    # prefill that wrote into pair 0's chips would corrupt pair 0's rows, which the contract compares)
    x, d, ro_ = torch.tensor(orc["x"], dtype=torch.int64), torch.tensor(orc["d"], dtype=torch.int64), orc["round"]
    got = one_round(x, d)
    gate = judge(x, d, ro_, got)
    rec(ev="round", ok=gate["ok"], n=n, B=B, accepted=sum(gate["accepted"]), y0_equal=sum(gate["y0_equal"]), y1_equal_accepted=sum(e and c for e, c in zip(gate["y1_equal"], gate["accepted"])),
        y0_class=gate["y0_class"], y1_class=gate["y1_class"], drafts_equal=gate["drafts_equal"], d0_equal=gate["d0_equal"], d1_equal=gate["d1_equal"],
        oracle=dict(y0=ro_["y0"], y1=ro_["y1"], d0=ro_["d0"], d1=ro_["d1"]), sp4=dict(y0=got["y0"], y1=got["y1"], d0=got["d0"], d1=got["d1"]), secs=[round(ro_["secs"], 3), round(got["secs"], 3)])  # fmt: skip
    ok = bool(gate["ok"])
    for u in lanes:
        rep = ct.compare(
            wp0b_gate.mask_odd_tail_ring(snaps[u], n), wp0b_gate.mask_odd_tail_ring(orc["snaps"][u], n), profile
        )
        summ, na = ct.summary(rep), nonown.get(u, {})
        cls1_old = wp0b_gate.first_class(res[u], orc["x"][u], marg[u]["gap"], sr.MARGIN_NEAR_TIE)
        new1 = classify_rows(
            [res[u]], [orc["x"][u]], orc["first_row"][u].unsqueeze(0), [marg[u]], frow[u].unsqueeze(0), vocab, k
        )[0]
        ok &= new1["cls"] in wp0b_gate.PASS and bool(summ["ok"]) and all(v == 0.0 for v in na.values())
        fc = wp0b_gate.lane_classes(gate, u)
        rec(ev="user", lane=u, n=n, first=res[u], first_oracle=orc["x"][u], first_class=cls1_old, first_class_new=new1["cls"], first_new=new1, first_margin=marg[u], first_margin_oracle=orc["first_m"][u],
            follow_class=fc, follow_class_new=fc, y0=got["y0"][u], y0_oracle=ro_["y0"][u], y1=got["y1"][u], y1_oracle=ro_["y1"][u], draft=orc["d"][u], accepted=gate["accepted"][u],
            tap_pcc=[round(ct.pcc(taps[u][0], orc["tap0"][u][0]), 6)], contract_ok=summ["ok"], kinds=summ["kinds"], gdn_skew=ct.gain_skew(rep, "gdn_state"), nonowner_ok=all(v == 0.0 for v in na.values()))  # fmt: skip
    for u in lanes:
        driver.release(f"u{u}")

    def force_accept():
        """Second pass, d := the first pass's oracle y0 (accepted by construction), R0 = (x, d) and R1 = (y1, d1, positions + 2), oracle vs SP4 state; the SP4 state commits with the oracle's accept flags."""
        fa_cache = cache.with_name(cache.name.replace("v2users_", "v2fa_"))
        fa = torch.load(fa_cache, weights_only=False) if fa_cache.exists() and not a.no_cache else None
        if fa is None:
            t0 = time.time()
            x_o, _, pos_o, _ = model.feed_prompts(prompts)  # resets the state, as the first pass' oracle
            io.sync()
            if not (pos_o == n).all():
                raise RuntimeError(f"feed_prompts ended at positions {pos_o.tolist()}, expected {n}")
            r0 = one_round(x_o, torch.tensor(orc["round"]["y0"], dtype=torch.int64))
            r1 = one_round(
                torch.tensor(r0["y1"], dtype=torch.int64), torch.tensor(r0["d1"], dtype=torch.int64), pos + 2
            )
            fa = dict(x=x_o.tolist(), r0=r0, r1=r1)
            torch.save(fa, fa_cache)
            rec(
                ev="oracle_fa",
                secs=round(time.time() - t0, 1),
                x_same=fa["x"] == orc["x"],
                accepted_r0=int(sum(r0["acc"])),
                accepted_r1=int(sum(r1["acc"])),
            )
        else:
            rec(ev="oracle_fa_cached", path=str(fa_cache))
        model.reset_state()
        io.sync()
        for u in lanes:
            driver.prefill_forward(prompts[u].tolist(), f"f{u}", user=u)
        io.sync()
        t = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
        d_fa = orc["round"]["y0"]
        rounds = (
            ("R0", t(fa["x"]), t(d_fa), fa["r0"], one_round(t(fa["x"]), t(d_fa), acc=fa["r0"]["acc"])),
            ("R1", t(fa["r0"]["y1"]), t(fa["r0"]["d1"]), fa["r1"], None),
        )
        ok_fa = True
        for i, (name, x_, d_, ro, got_) in enumerate(rounds):
            if got_ is None:
                got_ = one_round(x_, d_, pos + 2, acc=ro["acc"])
            gt = judge(x_, d_, ro, got_)
            ok_fa &= bool(gt["ok"])
            rec(ev="round_fa", which=name, ok=gt["ok"], n=n, B=B, accepted=sum(gt["accepted"]), y0_equal=sum(gt["y0_equal"]), y1_equal_accepted=sum(e and c for e, c in zip(gt["y1_equal"], gt["accepted"])),
                y0_class=gt["y0_class"], y1_class=gt["y1_class"], drafts_equal=gt["drafts_equal"], oracle=dict(y0=ro["y0"], y1=ro["y1"], d0=ro["d0"], d1=ro["d1"]), sp4=dict(y0=got_["y0"], y1=got_["y1"], d0=got_["d0"], d1=got_["d1"]))  # fmt: skip
        for u in lanes:
            driver.release(f"f{u}")
        rec(
            ev="fa_summary",
            ok=ok_fa,
            all_accepted_r0=bool(all(rounds[0][3]["acc"])),
            accepted_r1=int(sum(fa["r1"]["acc"])),
            x_same=fa["x"] == orc["x"],
        )
        return ok_fa

    if getattr(a, "force_accept", False):
        ok = force_accept() and ok
    return ok


def batch_lanes(n_rows: int, users: int, b: int, order=None) -> list[int]:
    """Dataset indices of the ``users`` lanes of batch ``b``; ``--all``: the last batch is padded with -1 (a lane that repeats the batch's first question, never scored)."""
    order = list(range(n_rows)) if order is None else order
    q = order[users * b : users * (b + 1)]
    return q + [-1] * (users - len(q))


def run_gsm8k(a, rec, model, io, driver):
    sys.path.insert(0, str(Path(sr.__file__).resolve().parents[1] / "mtp"))
    from gsm8k_batches import fewshot_prefix, load_all_rows, load_rows

    rows, tk = load_all_rows() if a.all else load_rows(192, a.nq)  # --all: the whole test split, unfiltered
    prefix = (
        fewshot_prefix(a.fewshot) if a.fewshot else ""
    )  # k-shot: every prompt starts with the same k solved TRAIN examples (long prompts: p >= 128)
    prompts_all = [tk.encode(prefix + r[0]).ids for r in rows]
    if prefix:
        npre = len(tk.encode(prefix).ids)
        assert all(
            x[:npre] == prompts_all[0][:npre] for x in prompts_all
        ), "the few-shot prefix must tokenize identically in every prompt"
        rec(
            ev="fewshot",
            k=a.fewshot,
            prefix_tokens=npre,
            plen_min=min(map(len, prompts_all)),
            plen_max=max(map(len, prompts_all)),
        )
    order = sorted(range(len(rows)), key=lambda q: (len(prompts_all[q]), q)) if a.sorted else list(range(len(rows)))
    PF.mkdir(parents=True, exist_ok=True)
    nbat = -(-len(rows) // a.users) if a.all else a.nq
    for b in range(nbat) if a.batches is None else [int(x) for x in a.batches.split(",")]:
        dump = PF / f"{a.label}_b{b}.pt"
        if a.resume and dump.exists():
            rec(ev="resume_skip", b=b, path=str(dump))
            continue
        U = a.users
        qidx = batch_lanes(len(rows), U, b, order) if a.all else order[U * b : U * (b + 1)]
        prompts = [prompts_all[q if q >= 0 else qidx[0]] for q in qidx]
        plen = [len(x) for x in prompts]
        t0 = time.time()
        if (
            a.entry
        ):  # the PRODUCT path (ttnn/prefill/entry.py): policy, serial prefills, fallback; QWEN4_PREFILL_STRICT=1 makes a failure fatal
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

            model.reset_state()
            io.sync()
            pf = entry.prefill_batch(model, prompts, driver=driver, io=io, mode_="sp4", requested=None if a.p == "auto" else int(a.p), floor_=a.min_n, rec=lambda **k: rec(b=b, **k), rid=f"q{b}_")  # fmt: skip
            p, first, fell_back = pf.p, (pf.first if pf.p else None), pf.fell_back
            if 0 < p < 128:
                rec(
                    ev="small_n",
                    b=b,
                    p=p,
                    note="entry path: prefill below 128 tokens (summary parity with the inline path)",
                )
            if not p:
                model.reset_state()
                io.sync()
        else:
            p, policy = lockstep.choose_p(plen, None if a.p == "auto" else int(a.p), a.min_n)
            rec(
                b=b, **policy
            )  # SP4 prefill only from QWEN4_PREFILL_MIN_N (default 128) tokens on, else prefill by decode
            model.reset_state()
            io.sync()
            first, fell_back = None, False
        if (
            not a.entry and 0 < p < 128
        ):  # n_pad = 128 path: validated per op on chip, not yet as an SP4 integration (QSA tp < n_pad glue, HC at 32 rows, unified at T = 128)
            rec(
                ev="small_n",
                b=b,
                p=p,
                note="prefill below 128 tokens; an exception falls back to p = 0 (prefill by decode) for the whole batch",
            )
        if p and not a.entry:
            first = []
            try:
                for u in range(U):
                    r = driver.prefill_forward(prompts[u][:p], f"q{b}_{u}", user=u)
                    first.append(r.first_token)
                io.sync()
            except (
                Exception
            ) as e:  # noqa: BLE001  host-side failure only; a hang / numerics failure is caught by the pair smoke (u_pair, N=40)
                rec(ev="fallback", b=b, p=p, lane=len(first), err=repr(e)[:400], tb=traceback.format_exc()[-1200:],
                    note="*** SP4 prefill FAILED: this batch runs with p = 0 (prefill by decode) ***")  # fmt: skip
                for u in range(U):
                    try:
                        driver.release(f"q{b}_{u}")
                    except Exception:  # noqa: BLE001  lanes after the failing one were never bound
                        pass
                model.reset_state()
                io.sync()
                p, first, fell_back = 0, None, True
        t1 = time.time()

        def step(t, fed):
            r = model.step(torch.tensor(fed + [0] * (LANES - U), dtype=torch.int64))
            return [int(x) for x in r.tokens[:U]]

        total = a.steps or (
            max(plen) + 271 if a.fewshot else 345
        )  # 345 = the 0-shot baseline dumps; k-shot: 271 generated tokens after the longest prompt
        ids = lockstep.decode(prompts, p, total, step, first)
        io.sync()
        for u in range(U) if p else ():
            driver.release(f"q{b}_{u}")
        tmp = dump.with_suffix(
            ".pt.tmp"
        )  # atomic: a SIGTERM mid-save must not leave a half file that --resume would skip
        torch.save(dict(tokens=torch.tensor(ids), plen=torch.tensor(plen), qidx=qidx, p=p, first=first), tmp)
        os.replace(tmp, dump)
        dec_s = time.time() - t1
        rec(ev="batch", b=b, p=p, plen_min=min(plen), plen_max=max(plen), prefilled_frac=round(p * U / sum(plen), 3),
            prefill_s=round(t1 - t0, 1), decode_s=round(dec_s, 1), first=first, fell_back=fell_back,
            traced=a.traced, decode_steps=total - p, ms_per_step=round(1000 * dec_s / max(1, total - p), 1), trace_stats=dict(model.stats))  # fmt: skip
    return True


def run_gsm_div(a, rec, model, io):
    """Oracle logit gap at the FIRST DIVERGENCE of each own GSM8K generation (``--own-labels``) from the baseline generation: replay the baseline tokens
    teacher-forced through the p = 0 decode path (the baseline state exactly, g_ctrl reproduces it 96/96), and at the step that produced generation token d read
    the logit row.  gap = top-1 logit - logit of OUR token (rank-free; near_tie iff <= ``sr.MARGIN_NEAR_TIE``): near-tie flips = greedy chaos, larger gaps = a state error.
    """
    import gsm8k_compare as gc

    owns = {lb: gc.load(lb) for lb in a.own_labels.split(",")}
    for b, (qs, btok, plen) in enumerate(
        gc.load_batches(a.base_label)
    ):  # the base run's own lane composition (same-composition control)
        if a.batches is not None and b not in [int(x) for x in a.batches.split(",")]:
            continue
        ids = [btok[u].tolist() for u in range(len(qs))]
        need = {}  # step -> [(lane, label, d, own token)]
        for u, q in enumerate(qs):
            for lb, own in owns.items():
                if q not in own:
                    continue
                g, h = own[q][0][plen[u] :], ids[u][plen[u] :]
                d = next((i for i in range(min(len(g), len(h))) if g[i] != h[i]), None)
                if d is not None:
                    need.setdefault(plen[u] + d - 1, []).append((u, lb, d, g[d]))
        if not need:
            continue
        model.reset_state()
        io.sync()
        t0 = time.time()
        for t in range(max(need) + 1):
            model.step(torch.tensor([x[t] for x in ids], dtype=torch.int64))
            if t not in need:
                continue
            rows = {}
            lane_margins(model, io, sorted({u for u, *_ in need[t]}), rows)
            for u, lb, d, tok in need[t]:
                r = rows[u].float()
                top = r.topk(4)
                gap = float(r.max() - r[tok])
                rec(ev="div", own=lb, q=qs[u], lane=u, plen=plen[u], d=d, step=t, own_tok=tok, base_tok=ids[u][plen[u] + d],
                    base_is_top1=int(top.indices[0]) == ids[u][plen[u] + d], top4=[int(i) for i in top.indices], top4_v=[round(float(x), 4) for x in top.values],
                    oracle_logit_own=round(float(r[tok]), 4), oracle_gap=round(gap, 4), cls="near_tie" if gap <= sr.MARGIN_NEAR_TIE else "REAL")  # fmt: skip
        io.sync()
        rec(ev="div_batch", b=b, steps=max(need) + 1, secs=round(time.time() - t0, 1))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["equal", "gsm8k", "gsm_div"], required=True)
    ap.add_argument(
        "--own-labels",
        default="gsm_pf,gsm_pf_uni",
        help="gsm_div: gsm_pf dumps whose first divergence from --base-label is measured",
    )
    ap.add_argument("--base-label", default="baseline")
    ap.add_argument("--chips", default="0,1,2,3")
    ap.add_argument("--fabric", default="ring", choices=["1d", "ring"])
    ap.add_argument("--layer-ids", default="all")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--root", default=sr.ROOT)
    ap.add_argument("--label", default="users")
    ap.add_argument("--cache", default=str(OUT / "oracle"))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument(
        "--dump-snaps",
        action="store_true",
        help="equal: save the SP4-side snapshot items (conv ring, R tap, GDN state, PLE ring, QSA index ring; not the big QSA pools) to OUT/sp4snaps/<label>.pt "
        "for per-row CPU analysis of a contract shortfall (diagnostic only: no gate or tolerance changes)",
    )
    ap.add_argument(
        "--g-offset", type=float, default=None, help="GDN prefill g += c (product: sp4_dev.PRODUCT_G_OFFSET = 2e-5)"
    )
    ap.add_argument("--qsa-mask", default=None)
    ap.add_argument("--l1-small", type=int, default=4096)
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--lanes", default="0,1,16,17", help="equal: the decode lanes of the users")
    ap.add_argument("--n", type=int, default=1024, help="equal: prompt length of every user")
    ap.add_argument("--follow", type=int, default=16, help="equal: teacher-forced decode steps after the first token")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--p",
        default="auto",
        help="gsm8k: hand-off position (auto = min prompt length of the batch | 0 = prefill by decode | N)",
    )
    ap.add_argument(
        "--min-n",
        type=int,
        default=None,
        help="gsm8k: SP4 prefill only if the common prefix >= this (default QWEN4_PREFILL_MIN_N, 128; 0 = always)",
    )
    ap.add_argument(
        "--entry",
        action="store_true",
        help="gsm8k: prefill through ttnn/prefill/entry.prefill_batch (the product path) instead of the inline loop",
    )
    ap.add_argument(
        "--batches",
        default=None,
        help="gsm8k: batch indices (default: all --nq of them, or with --all all of ceil(1319 / users))",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="gsm8k: the WHOLE GSM8K test split (1319 questions, dataset order, no length filter; the last batch is padded with unscored lanes, qidx -1) instead of the 96-190 long-solution questions of --nq",
    )
    ap.add_argument(
        "--nq",
        type=int,
        default=3,
        help="gsm8k: 32-question batches of the question set (3 = the 96 of gsm8k_score.json; at most 5 eligible)",
    )
    ap.add_argument(
        "--users",
        type=int,
        default=32,
        help="gsm8k: lanes per batch (16 on a single QSA pair: lanes >= 16 would alias the pair's pool slots)",
    )
    ap.add_argument(
        "--sorted",
        action="store_true",
        help="gsm8k: batches of 32 by ascending prompt length (more of each prompt prefilled)",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="gsm8k: total positions per lane (default 345 = the 0-shot baseline dumps; k-shot: longest prompt + 271)",
    )
    ap.add_argument("--fewshot", type=int, default=0, help="gsm8k: k-shot prefix (5 = the long-prompt gate)")
    ap.add_argument(
        "--traced",
        action="store_true",
        help="gsm8k decode with captured traces (default eager, the harness of the long gate); ring decode traced == eager bit-identical (D-20, D-39)",
    )
    ap.add_argument("--resume", action="store_true", help="gsm8k: skip batches whose <label>_b<i>.pt dump exists")
    ap.add_argument(
        "--v2",
        action="store_true",
        help="equal (WP0b): the MtpV2Model build (needs --live B in {4, 8, 16} and the 4-chip ring): SP4 prefill of B users into the V2 state, contract + one V2 round vs the forced-round oracle",
    )
    ap.add_argument("--live", type=int, default=None, help="--v2: the B live users (lanes 0..B-1, B / 2 per QSA pair)")
    ap.add_argument(
        "--force-accept",
        action="store_true",
        help="--v2: a second pass with d := the oracle's y0 (all users accepted), two rounds per state: the accepted path (y1, 2-row advance, commit) after the SP4 hand-off",
    )
    ap.add_argument(
        "--tap-router",
        action="store_true",
        help="equal: router tap (router_tap.py: logging only, eager): MoE input + router logits / top-8 of the last 3 rows, decode oracle vs SP4, per layer -> OUT/router_tap/<label>.pt",
    )
    a = ap.parse_args()
    jl = OUT / f"{a.label}.jsonl"

    def rec(**kw):
        kw.setdefault("label", a.label)
        line = json.dumps(kw, default=str)
        print(line, flush=True)
        with open(jl, "a") as f:
            f.write(line + "\n")

    if a.qsa_mask is not None:
        os.environ[sp4_dev.QSA_MASK_ENV] = a.qsa_mask
    if a.v2:
        if (
            a.mode != "equal"
            or a.live not in (4, 8, 16)
            or a.fabric != "ring"
            or len(a.chips.split(",")) != 4
            or a.traced
            or a.tap_router
        ):
            raise SystemExit("--v2 needs --mode equal --live {4,8,16} --fabric ring --chips 0,1,2,3, eager (no --traced / --tap-router)")  # fmt: skip
        a.lanes = ",".join(str(i) for i in range(a.live))  # the V2 round takes ALL B users
    rec(
        ev="args",
        **vars(a),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        env={k: v for k, v in os.environ.items() if k.startswith("QWEN4_")},
    )
    ok, t0 = False, time.time()
    mesh, chips, model, io, driver = build(a)
    try:
        rec(ev="built", secs=round(time.time() - t0, 1))
        if a.mode == "equal" and a.v2:
            ok = run_equal_v2(a, rec, model, io, driver, chips)
        elif a.mode == "equal":
            ok = run_equal(a, rec, model, io, driver, chips)
        elif a.mode == "gsm8k":
            ok = run_gsm8k(a, rec, model, io, driver)
        else:
            ok = run_gsm_div(a, rec, model, io)
    except BaseException as e:  # noqa: BLE001
        rec(ev="error", err=repr(e)[:600], tb=traceback.format_exc()[-1800:])
        raise
    finally:
        rec(ev="verdict", ok=ok)
        try:
            msl.MeshSlices.reset_programs()
            ttnn.close_mesh_device(mesh)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
