# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B6 SP4 prefill integration run on a REAL 1xK mesh (K = 4 ring, 2 pair): prefill by decode steps (the oracle) vs the SP4 prefill of the SAME prompt,
decode state compared item by item with ``contract.py``, then follow-up decode steps from both states.

  python sp4_run.py --chips 0,1 --fabric 1d   --layer-ids 0,1,2,3 --n 256 --chunk 128 --label pair_a
  python sp4_run.py --chips 0,1,2,3 --fabric ring --layer-ids all  --n 1024 --chunk 1024 --label ring_1k

  run it as   chips.sh run b6-prefill -- timeout -s TERM 3000 python sp4_run.py ...      (the pair needs  chips.sh acquire b6-prefill 240 0 1)

Steps: build ONE decode ``Qwen4Model`` with ``sp4_dev`` layer / parts factories (decode + prefill views from the same converter files) ->
  oracle: ``reset_state``, n decode steps of the prompt in lane L (the other lanes feed token 0), snapshot, F greedy follow-ups -> ``reset_state`` ->
  SP4: ``PrefillDriver.prefill_forward`` (chunks of ``--chunk``), snapshot, first token, F greedy follow-ups -> compare.
The oracle snapshot is cached (``--cache``) so the SP4 variants of one prompt do not re-run the n decode steps.
"""

import argparse
import gc
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6/integ")
os.environ.pop("QWEN4_LAYER_IMPL", None)
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import contract as ct  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
LANE_USERS = 32


def prompt_tokens(n: int, seed: int, text: bool = False) -> np.ndarray:
    """``text``: the first n tokens of the committed English doc paragraphs (tests/perf/accuracy/prompts_docs.json, rotated by ``seed`` paragraphs) -
    real routing / logits instead of the near-ties of random token ids."""
    if text:
        from tokenizers import Tokenizer

        from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

        paras = json.loads((Path(__file__).parents[1] / "accuracy" / "prompts_docs.json").read_text())
        paras = paras[seed % len(paras) :] + paras[: seed % len(paras)]
        ids = Tokenizer.from_file(str(next(Path(SNAPSHOT).rglob("tokenizer.json")))).encode(" ".join(paras)).ids
        assert len(ids) >= n, (len(ids), n)
        return np.asarray(ids[:n], dtype=np.int64)
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, CFG.vocab_size, (n,), generator=g).numpy().astype(np.int64)


def gsm8k_prompt(seed: int, shots: int = 5) -> np.ndarray:
    """lm-eval style few-shot GSM8K prompt (public test split from the HF cache, annotation-stripped solutions): ``shots`` solved examples then one question and
    ``Answer:`` - the model's continuation is a chain-of-thought opening.  ~1K tokens; ``seed`` picks the examples."""
    import glob
    import re

    import pyarrow as pa
    from tokenizers import Tokenizer

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

    arrow = glob.glob(str(Path.home() / ".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow"))[0]
    with open(arrow, "rb") as f:
        table = pa.ipc.open_stream(f).read_all()
    qs, ans = table.column("question").to_pylist(), table.column("answer").to_pylist()
    off = (seed * (shots + 1)) % (len(qs) - shots - 1)
    text = (
        "".join(f"Question: {qs[i]}\nAnswer: {re.sub(r'<<[^>]*>>', '', ans[i])}\n\n" for i in range(off, off + shots))
        + f"Question: {qs[off + shots]}\nAnswer:"
    )
    ids = Tokenizer.from_file(str(next(Path(SNAPSHOT).rglob("tokenizer.json")))).encode(text).ids
    return np.asarray(ids, dtype=np.int64)


def lane_tokens(tok: int, lane: int) -> torch.Tensor:
    t = torch.zeros(LANE_USERS, dtype=torch.int64)
    t[lane] = int(tok)
    return t


MARGIN_NEAR_TIE = 0.25  # logit units: two bf16 ulps of a logit in [16, 32)


def lane_margin(model, io, lane: int) -> dict:
    """Top-1 / top-2 logit of ``lane`` over the whole vocabulary, recomputed from the R_head tap with the model's own head (the greedy tail keeps only the
    max per vocab shard).  ``ids`` are global ids (shard d holds ids [d * V/K, (d + 1) * V/K))."""
    lg = model.parts.head_logits(model.R_head)
    try:
        v = torch.cat([io.read(lg, d).float().reshape(-1, int(lg.shape[-1]))[lane] for d in range(io.k)])
    finally:
        ttnn.deallocate(lg)
    t = v.topk(4)
    return dict(
        v=[round(float(x), 4) for x in t.values],
        ids=[int(i) for i in t.indices],
        gap=round(float(t.values[0] - t.values[1]), 4),
    )


def classify_flips(own, ref, own_toks, ref_toks) -> list:
    """Per compared token: 'same', 'near_tie' or 'REAL'.  The two runs disagree about the ORDER of tokens whose logits differ by <= MARGIN_NEAR_TIE (two bf16
    ulps): the flipped token is within that of the reference's top-1 in the reference's own top-4, or the reference's token is within that of this run's top-1
    in this run's top-4.  Anything else is REAL."""

    def near(m, tok):  # logit gap between m's top-1 and ``tok`` (None if tok is not in m's top-4)
        return m["v"][0] - m["v"][m["ids"].index(tok)] if tok in m["ids"] else None

    out = []
    for o, r, ot, rt in zip(own, ref, own_toks, ref_toks):
        if ot == rt:
            out.append("same")
            continue
        gaps = [g for g in (near(r, ot), near(o, rt)) if g is not None]
        out.append("near_tie" if gaps and min(gaps) <= MARGIN_NEAR_TIE else "REAL")
    return out


def cont_report(mode, first_p, m0, toks, taps, cm, oracle, ofm) -> dict:
    """Greedy ('greedy': each run feeds its own argmax) or teacher-forced ('forced': both feed the oracle's tokens) continuation of the prefill-written state
    vs the prefill-by-decode state.  Greedy: first divergence in the generated sequence [first token, step 0, step 1, ...] with the top-1/top-2 gaps of
    both runs at that position; forced: per-step argmax agreement, tap PCC and gap difference (a slow drift of the state shows as a growing gap difference
    / falling tap PCC)."""
    ot, of, om = oracle["cont_tokens"], oracle["first"], oracle["cont_margins"]
    mp = [m0] + cm  # margin of the position that produced sequence element j
    mo = [ofm] + om
    seq_p, seq_o = [first_p] + list(toks), [of] + list(ot)
    pcc = [round(ct.pcc(x, y), 6) for x, y in zip(taps, oracle["cont_taps"])]
    gd = [round(a["gap"] - b["gap"], 3) for a, b in zip(mp, mo)]
    out = dict(mode=mode, steps=len(toks), tap_pcc=pcc, gap_diff=gd, mean_gap_diff=round(sum(gd) / len(gd), 4))
    if mode == "greedy":
        div = next((j for j, (x, y) in enumerate(zip(seq_p, seq_o)) if x != y), None)
        out.update(first_divergence=div, margin_prefill=mp[div] if div is not None else None, margin_oracle=mo[div] if div is not None else None,
                   cls=classify_flips([mp[div]], [mo[div]], [seq_p[div]], [seq_o[div]])[0] if div is not None else None,
                   tokens=seq_p, oracle_tokens=seq_o)  # fmt: skip
    else:
        cls = classify_flips(cm, om, list(toks), list(ot))
        out.update(
            n_same=sum(c == "same" for c in cls),
            flips=[(i, c) for i, c in enumerate(cls) if c != "same"],
            real_flips=cls.count("REAL"),
            flip_detail=[
                dict(step=i, cls=c, own=toks[i], ref=ot[i], own_m=cm[i], ref_m=om[i])
                for i, c in enumerate(cls)
                if c != "same"
            ],
        )
    return out


def follow(model, first: int, lane: int, steps: int, io, devices: int, tap: bool = False, force=None, margins=None):
    """Continuation of ONE lane (the others feed 0): tokens + the lane's R tap after every step (+ the residual of every sub-block of the first step).
    Greedy (each step feeds its own argmax) or, with ``force`` (the oracle's tokens), teacher-forced: step i + 1 feeds force[i], so a near-tied argmax
    that flips once does not turn the rest of the comparison into two unrelated sequences (``toks`` stays the model's own argmax per step).
    """
    toks, taps, resid, store = [], [], None, {}
    tok = first
    for i in range(steps):
        if tap and i == 0:
            for li, layer in zip(model.layer_ids, model.layers):
                layer.hc_write = _tap_wrap(layer.dec.hc_write, store, li)
        r = model.step(lane_tokens(tok, lane))
        if tap and i == 0:
            resid = {kk: _row(io.read(v, 0), lane) for kk, v in store.items()}
            for layer in model.layers:
                del layer.__dict__["hc_write"]
        toks.append(int(r.tokens[lane]))
        tok = int(force[i]) if force is not None else toks[-1]
        taps.append(io.read(model.R_head, 0).float().reshape(4, -1, 2048)[:, lane].clone())
        if margins is not None:
            margins.append(lane_margin(model, io, lane))
    return toks, taps, resid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", default="0,1")
    ap.add_argument("--fabric", default="1d", choices=["1d", "ring"])
    ap.add_argument("--layer-ids", default="0,1,2,3")
    ap.add_argument(
        "--n",
        default="256",
        help="prompt length, or a comma list (one oracle pass over the longest; follow-up steps after the last)",
    )
    ap.add_argument(
        "--repeat", type=int, default=1, help="SP4 prefills per n (the first compiles; the last one is the timing)"
    )
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--follow", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="run")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--cache", default=str(OUT / "oracle"))
    ap.add_argument("--no-oracle", action="store_true", help="SP4 only (no comparison): timing / smoke")
    ap.add_argument(
        "--save-snap", default=None, help="torch.save the SP4 snapshot of the last n here (offline per-head analysis)"
    )
    ap.add_argument(
        "--save-gdn",
        default=None,
        help="DIR: per n save the GDN state / conv ring of layers 0-2 (prefill, noise-chunk prefill, oracle) + the layer-0 mixer input rows",
    )
    ap.add_argument(
        "--noise-cont",
        action="store_true",
        help="also run the teacher-forced --cont continuation from the --noise-chunk prefill state (flips / tap PCC vs the oracle: the noise-floor control of the continuation gate)",
    )
    ap.add_argument(
        "--g-offset",
        type=float,
        default=None,
        help="GDN prefill g += c (the product config is sp4_dev.PRODUCT_G_OFFSET = 2e-5); default None = QWEN4_GDN_PREFILL_G_OFFSET / off",
    )
    ap.add_argument("--text", action="store_true", help="real-text prompt (doc paragraphs) instead of random token ids")
    ap.add_argument(
        "--gsm8k", action="store_true", help="5-shot GSM8K prompt (~1K tokens, ends with 'Answer:'); --n is ignored"
    )
    ap.add_argument(
        "--cont",
        type=int,
        default=0,
        help="greedy + teacher-forced continuation gate of this many tokens after the last n (needs the oracle)",
    )
    ap.add_argument(
        "--noise-chunk",
        type=int,
        default=0,
        help="also prefill with this chunk size and compare with the main chunking (noise floor)",
    )
    ap.add_argument("--noise-n", default="", help="comma list of n for --noise-chunk (default: all)")
    ap.add_argument(
        "--qsa-mask",
        default=None,
        help="QWEN4_PF_QSA_MASK: 0 | auto (mask the non-owner QSA pair when the mesh has both) | 1 | per-device own flags '1,0'",
    )
    ap.add_argument(
        "--isolation",
        action="store_true",
        help="pool isolation (needs --qsa-mask f0,f1,..): SP4 prefill unmasked vs masked; owner devices bit-equal, the others all zero (no oracle)",
    )
    ap.add_argument("--traced-oracle", action="store_true", help="oracle decode with traces (fast for long prompts)")
    ap.add_argument("--l1-small", type=int, default=4096)
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--profile", action="store_true", help="per-chunk wall time of every layer (sync after each)")
    ap.add_argument(
        "--tap-resid",
        action="store_true",
        help="residual of the last token after every sub-block, oracle vs SP4 (recomputes the oracle)",
    )
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jl = OUT / f"{a.label}.jsonl"

    def rec(**k):
        k.setdefault("label", a.label)
        line = json.dumps(k, default=str)
        print(line, flush=True)
        with open(jl, "a") as f:
            f.write(line + "\n")

    if a.qsa_mask is not None:
        os.environ[sp4_dev.QSA_MASK_ENV] = a.qsa_mask
    chips = [int(c) for c in a.chips.split(",")]
    k = len(chips)
    layer_ids = list(range(CFG.num_hidden_layers)) if a.layer_ids == "all" else [int(x) for x in a.layer_ids.split(",")]
    rec(ev="args", **vars(a), visible=os.environ.get("TT_VISIBLE_DEVICES"), layers=layer_ids)
    ring = a.fabric == "ring"
    topo = ttnn.Topology.Ring if ring else ttnn.Topology.Linear
    if k > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if ring else ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, k), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small)
    ok = False
    try:
        t0 = time.time()
        ms = msl.MeshSlices(mesh, chips)
        ms.install()
        holder: dict = {}
        try:
            model = M.Qwen4Model(
                mesh, CFG, a.root, chip=chips[0], layer_ids=layer_ids,
                layer_factory=msl.layer_factory(ms, sp4_dev.sp4_layer_factory(mbd.default_layer_factory, chips, holder)),
                parts_factory=msl.parts_factory(ms, sp4_dev.sp4_parts_factory(mbd.default_parts_factory)),
                hooks=M.RingHooks(cluster_axis=1, topology=topo, reduce_memory_config=ttnn.DRAM_MEMORY_CONFIG),
                options=M.ModelOptions(
                    split_trace=True, use_trace=a.traced_oracle, ring_devices=k, warm_calls=1, share_qsa_inputs=True,
                    ple_mode="mmap",
                ),
                log=lambda s: print("  " + s, flush=True),
            )  # fmt: skip
        finally:
            ms.uninstall()
        io = sp4_dev.MeshIO(mesh, chips, ms.topology, topo)
        holder["io"] = io
        rec(ev="built", secs=round(time.time() - t0, 1), uploads=ms.stats)
        driver, ops, seams = sp4_dev.build_driver(model, io, a.chunk, lanes=LANE_USERS, g_offset=a.g_offset)
        ns = [int(x) for x in str(a.n).split(",")]
        gsm = gsm8k_prompt(a.seed) if a.gsm8k else None
        if gsm is not None:
            ns = [len(gsm)]
        nmax = max(ns)
        assert not a.tap_resid or len(ns) == 1, "--tap-resid needs a single --n"
        prompt_full = (
            gsm if gsm is not None else prompt_tokens(nmax, a.seed, a.text)
        )  # decode is causal: the first n tokens of the longest prompt ARE the n-token prompt
        lane = a.lane
        p3 = lambda: (
            int(model.layers[0].mix.state.shape[0]) == 8 if model.layers[0].kind == "gdn" else True
        )  # noqa: E731

        def snap(n):
            return ct.snapshot(model, lane, n, io.read, devices=k, qusers=16, p3=p3())

        if a.isolation:
            assert a.qsa_mask and "," in a.qsa_mask, "--isolation needs --qsa-mask f0,f1,.."
            flags = sp4_dev.qsa_own_flags(a.qsa_mask, chips, lane // 16)
            pools = {}
            for mode in ("0", a.qsa_mask):
                os.environ[sp4_dev.QSA_MASK_ENV] = mode
                model.reset_state()
                io.sync()
                res = driver.prefill_forward(prompt_full.tolist(), "r0", user=lane)
                io.sync()
                pools[mode] = {kk: v for kk, v in snap(nmax).items() if kk.startswith("qsa_")}
                if mode != "0":
                    na = ct.nonowner_max_abs(model, lane, io.read, k, owners=lambda d: flags[d] > 0.5)
                driver.release("r0")
            same, zero = {}, {}
            for kk, v in pools[a.qsa_mask].items():
                d = int(kk.split("@")[1])
                if flags[d] > 0.5:
                    same[kk] = bool(torch.equal(v, pools["0"][kk]))
                else:
                    zero[kk] = float(v.abs().max())
            ok = all(same.values()) and all(x == 0.0 for x in na.values())
            rec(ev="isolation", ok=ok, owner_bit_equal=same, nonowner_snap_absmax=zero, nonowner_slot_absmax=na,
                finite=bool(all(torch.isfinite(v).all() for v in pools[a.qsa_mask].values())))  # fmt: skip
            return
        # ------------------------------------------------------------------------------------------------ oracle
        # prefill by decode steps; ONE pass over the longest prompt snapshots every requested n (the follow-up steps run once, after the last one)
        key = f"{a.chips.replace(',', '')}_L{'-'.join(map(str, layer_ids)) if len(layer_ids) < 8 else 'all'}_n{'-'.join(map(str, ns))}_s{a.seed}_lane{lane}"
        key += "_text" if a.text else ""
        key += f"_gsm{a.seed}" if a.gsm8k else ""
        key += f"_cont{a.cont}" if a.cont else ""
        cpath = Path(a.cache) / f"{key}.pt"
        oracle = None
        if not a.no_oracle:
            if cpath.exists() and not a.tap_resid:
                oracle = torch.load(cpath, weights_only=False)
                rec(ev="oracle_cached", path=str(cpath))
            else:
                t0 = time.time()
                model.reset_state()
                tok = None
                snaps, firsts, fmarg, fol_m = {}, {}, {}, []
                tap_o: dict = {}
                if a.tap_resid:
                    for li, layer in zip(model.layer_ids, model.layers):
                        layer.hc_write = _tap_wrap(layer.dec.hc_write, tap_o, li)
                for t in range(nmax):
                    r = model.step(lane_tokens(prompt_full[t], lane))
                    tok = int(r.tokens[lane])
                    if t % 64 == 0 or t == nmax - 1:
                        rec(ev="oracle_step", t=t, secs=round(time.time() - t0, 1))
                    if t + 1 in ns and t + 1 != nmax:
                        snaps[t + 1], firsts[t + 1] = snap(t + 1), tok
                        fmarg[t + 1] = lane_margin(model, io, lane)
                sn = snaps[nmax] = snap(nmax)
                firsts[nmax] = tok
                fmarg[nmax] = lane_margin(model, io, lane)
                resid = None
                if a.tap_resid:  # before the follow-up steps overwrite the tapped tensors
                    resid = {kk: _row(io.read(v, 0), lane) for kk, v in tap_o.items()}
                    tap_o.clear()
                    for layer in model.layers:
                        del layer.__dict__["hc_write"]
                toks, taps, resid_f = follow(
                    model, tok, lane, max(a.follow, a.cont), io, k, tap=a.tap_resid, margins=fol_m
                )
                oracle = dict(
                    snaps=snaps, firsts=firsts, snap=sn, first=tok, follow=toks[: a.follow], taps=taps[: a.follow],
                    secs=time.time() - t0, first_margins=fmarg, follow_margins=fol_m[: a.follow],
                    cont_tokens=toks, cont_taps=taps, cont_margins=fol_m,
                )  # fmt: skip
                if resid is not None:
                    oracle["resid"], oracle["resid_f"] = resid, resid_f
                cpath.parent.mkdir(parents=True, exist_ok=True)
                torch.save(oracle, cpath)
                rec(
                    ev="oracle",
                    firsts=firsts,
                    follow=toks,
                    secs=round(oracle["secs"], 1),
                    first_margins=fmarg,
                    follow_margins=fol_m[: a.follow],
                )
            oracle.setdefault("snaps", {nmax: oracle["snap"]})  # caches of the single-n format
            oracle.setdefault("firsts", {nmax: oracle["first"]})
        # ------------------------------------------------------------------------------------------------ SP4 prefill
        if a.profile:
            _install_profile(ops, rec)
        mix_tap: list = []
        if a.save_gdn:
            Path(a.save_gdn).mkdir(parents=True, exist_ok=True)
            ops.layers[0].mixer = _tap_mixer(ops.layers[0].mixer, mix_tap, io)
        for n in ns:
            last = n == nmax
            prompt = prompt_full[:n]
            for rep_i in range(
                a.repeat
            ):  # repeats > 1: the first one pays the program compile, the last one is the timing
                model.reset_state()
                io.sync()
                t0 = time.time()
                tap_p: dict = {}
                mix_tap.clear()
                if a.tap_resid:
                    for li, layer in zip(model.layer_ids, ops.layers):
                        layer.hc_write = _tap_wrap_pf(layer.hc_write, tap_p, li)
                res = driver.prefill_forward(prompt.tolist(), "r0", user=lane)
                io.sync()
                wall = time.time() - t0
                rec(ev="prefill", n_req=n, rep=rep_i, first=res.first_token, n=res.n_tokens, wall_s=round(wall, 3), timings=res.timings,
                    seams=seams.count, stage_s=round(ops.t_stage, 3), tok_per_s=round(res.n_tokens / wall, 1),
                    chunks=[c.n_real for c in res.chunks])  # fmt: skip
                if a.profile:
                    rec(
                        ev="profile",
                        n_req=n,
                        rep=rep_i,
                        ms={kk: round(v * 1e3, 2) for kk, v in sorted(ops.profile.items())},
                    )
                    ops.profile.clear()
                if rep_i + 1 < a.repeat:
                    driver.release("r0")
            m_first = lane_margin(
                model, io, lane
            )  # R_head = the lane tile of the prefill head (before any follow-up step)
            if a.tap_resid and oracle is not None and "resid" in oracle:
                ch = res.chunks[-1]
                m = ch.n_pad // k
                owner, row = (ch.n_real - 1) // m, (ch.n_real - 1) % m
                cmp_ = {}
                for kk, v in tap_p.items():
                    x = _row(io.read(v, owner), row)
                    cmp_[f"{kk[0]}.{kk[1]}"] = [
                        round(ct.pcc(x, oracle["resid"][kk]), 6),
                        round(ct.gain(x, oracle["resid"][kk]), 5),
                    ]
                rec(ev="resid_pcc_gain", items=cmp_)
            sn = snap(n)
            if a.save_snap and last:
                torch.save(sn, a.save_snap)
            if a.save_gdn:
                _save_gdn(a.save_gdn, f"state_n{n}_prefill_c{a.chunk}", sn)
                if oracle is not None:
                    _save_gdn(a.save_gdn, f"state_n{n}_oracle", oracle["snaps"][n])
                if last:
                    torch.save(
                        {"tokens": prompt_full[:n], "mixer_in_L0": torch.cat(mix_tap)[:n], "lane": lane, "n": n},
                        f"{a.save_gdn}/mixer_in_L0_n{n}.pt",
                    )
            fl = sp4_dev.qsa_own_flags(os.environ.get(sp4_dev.QSA_MASK_ENV, "auto"), chips, lane // 16)
            if (
                fl is not None
            ):  # masked pool writes: the chips that do not own the lane's pool must not have been touched
                na = ct.nonowner_max_abs(model, lane, io.read, k, owners=lambda d: fl[d] > 0.5)
                rec(
                    ev="nonowner_untouched",
                    n_req=n,
                    ok=all(v == 0.0 for v in na.values()),
                    absmax=max(na.values(), default=0.0),
                    n=len(na),
                )
            if oracle is not None:
                rep = ct.compare(sn, oracle["snaps"][n])
                summ = ct.summary(rep)
                om = oracle.get("first_margins", {}).get(n)
                rec(ev="contract", n_req=n, ok=summ["ok"], kinds=summ["kinds"], missing=summ["missing"],
                    first_ok=res.first_token == oracle["firsts"][n], prefill_first=res.first_token, oracle_first=oracle["firsts"][n],
                    first_margin_prefill=m_first, first_margin_oracle=om,
                    first_class=classify_flips([m_first], [om], [res.first_token], [oracle["firsts"][n]])[0] if om else None)  # fmt: skip
                for kind in ("gdn_state", "qsa_kv_rows", "qsa_index_keys"):
                    rec(ev="gain_skew", n_req=n, kind=kind, **ct.gain_skew(rep, kind))
                worst = sorted(((v.get("pcc", 1.0), kk) for kk, v in rep["items"].items()))[:12]
                rec(ev="worst", n_req=n, items=[(round(p, 6), kk) for p, kk in worst])
                if last:
                    # teacher-forced: the oracle's first token feeds both continuations (a random prompt has near-tied logits: the argmax may differ
                    # and would make the two continuations incomparable although the states agree)
                    fm: list = []
                    toks, taps, resid_f = follow(
                        model,
                        oracle["first"],
                        lane,
                        a.follow,
                        io,
                        k,
                        tap=a.tap_resid,
                        force=oracle["follow"],
                        margins=fm,
                    )
                    if resid_f is not None and "resid_f" in oracle:
                        rec(
                            ev="follow_resid_pcc_gain",
                            items={
                                f"{kk[0]}.{kk[1]}": [
                                    round(ct.pcc(v, oracle["resid_f"][kk]), 6),
                                    round(ct.gain(v, oracle["resid_f"][kk]), 5),
                                ]
                                for kk, v in resid_f.items()
                            },
                        )
                    same = [x == y for x, y in zip(toks, oracle["follow"])]
                    tap_pcc = [round(ct.pcc(x, y), 6) for x, y in zip(taps, oracle["taps"])]
                    om = oracle.get("follow_margins")
                    cls = classify_flips(fm, om, toks, oracle["follow"]) if om else None
                    rec(
                        ev="follow",
                        n_req=n,
                        tokens=toks,
                        oracle=oracle["follow"],
                        same=same,
                        n_same=sum(same),
                        tap_pcc=tap_pcc,
                        margin_prefill=fm,
                        margin_oracle=om,
                        flips=cls,
                        real_flips=(cls.count("REAL") if cls else None),
                    )
            elif last:
                toks, _, _ = follow(model, res.first_token, lane, a.follow, io, k)
                rec(ev="follow", n_req=n, tokens=toks)
            driver.release("r0")
            if (
                a.cont and last and oracle is not None and "cont_tokens" in oracle
            ):  # fresh prefill, then 'cont' decode steps from the prefill-written state
                for mode in ("greedy", "forced"):
                    model.reset_state()
                    io.sync()
                    r2 = driver.prefill_forward(prompt.tolist(), "r0", user=lane)
                    io.sync()
                    m0, cm = lane_margin(model, io, lane), []
                    toks_c, taps_c, _ = follow(
                        model, oracle["first"] if mode == "forced" else r2.first_token, lane, a.cont, io, k,
                        force=oracle["cont_tokens"] if mode == "forced" else None, margins=cm,
                    )  # fmt: skip
                    driver.release("r0")
                    rec(
                        ev="cont",
                        n_req=n,
                        **cont_report(mode, r2.first_token, m0, toks_c, taps_c, cm, oracle, oracle["first_margins"][n]),
                    )
            if a.noise_chunk and (not a.noise_n or n in [int(x) for x in a.noise_n.split(",")]):
                drv2, _, _ = sp4_dev.build_driver(model, io, a.noise_chunk, lanes=LANE_USERS)
                model.reset_state()
                io.sync()
                r3 = drv2.prefill_forward(prompt.tolist(), "r1", user=lane)
                io.sync()
                sn2 = snap(n)
                if a.noise_cont and last and oracle is not None and "cont_tokens" in oracle:
                    m0, cm = lane_margin(model, io, lane), []
                    toks_c, taps_c, _ = follow(
                        model, r3.first_token, lane, a.cont, io, k, force=oracle["cont_tokens"], margins=cm
                    )
                    rec(
                        ev="cont",
                        n_req=n,
                        chunk=a.noise_chunk,
                        **cont_report(
                            "forced", r3.first_token, m0, toks_c, taps_c, cm, oracle, oracle["first_margins"][n]
                        ),
                    )
                if a.save_gdn:
                    _save_gdn(a.save_gdn, f"state_n{n}_prefill_c{a.noise_chunk}", sn2)
                drv2.release("r1")
                skew = lambda rp: {
                    kd: ct.gain_skew(rp, kd) for kd in ("gdn_state", "qsa_kv_rows", "qsa_index_keys")
                }  # noqa: E731
                rp = ct.compare(sn2, sn)  # the other chunking vs the main one, same prompt, same weights
                rec(ev="noise_floor", n_req=n, chunk_main=a.chunk, chunk_other=a.noise_chunk, first_other=r3.first_token, first_main=res.first_token,
                    kinds=ct.summary(rp)["kinds"], skew=skew(rp))  # fmt: skip
                if oracle is not None:
                    rq = ct.compare(sn2, oracle["snaps"][n])
                    rec(
                        ev="noise_vs_oracle",
                        n_req=n,
                        chunk_other=a.noise_chunk,
                        kinds=ct.summary(rq)["kinds"],
                        skew=skew(rq),
                    )
        ok = True
    except BaseException as e:  # noqa: BLE001
        rec(ev="error", err=repr(e)[:600], tb=traceback.format_exc()[-1800:])
        raise
    finally:
        rec(ev="verdict", ok=ok)
        try:
            msl.MeshSlices.reset_programs()
            gc.collect()
            ttnn.close_mesh_device(mesh)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _tap_mixer(orig, store, io):
    """Layer-0 mixer input (the all-gathered normed HC read, bf16 [n_real, 2048]) of every chunk."""

    def mixer(x_full, ctx, carry):
        store.append(io.read(x_full, 0).bfloat16().reshape(-1, 2048)[: ctx.n_real].clone())
        return orig(x_full, ctx, carry)

    return mixer


def _save_gdn(d, tag, sn, layers=(0, 1, 2)):
    import re

    keep = {}
    for kk, v in sn.items():
        m = re.match(r"(gdn_state|gdn_conv_ring)\[(\d+)\]@", kk)
        if m and int(m.group(2)) in layers:
            keep[kk] = v
    torch.save(keep, f"{d}/{tag}.pt")


def _row(t, r):
    """Row ``r`` of a [1, streams, rows, 2048] tensor -> [streams, 2048] fp32."""
    return t.float().reshape(t.shape[1], -1, 2048)[:, r].clone()


def _tap_wrap(orig, store, li):
    def hc_write(which, reduced, R, coef, **kw):
        out = orig(which, reduced, R, coef, **kw)
        store[(li, which)] = out
        store[(li, which + ".reduced")] = reduced
        return out

    return hc_write


def _tap_wrap_pf(orig, store, li):
    def hc_write(which, out, R, coef):
        r = orig(which, out, R, coef)
        store[(li, which)] = r
        store[(li, which + ".reduced")] = out
        return r

    return hc_write


def _install_profile(ops, rec):
    """Wrap every layer op with a sync + wall clock accumulator (eager profiling only)."""
    acc: dict = {}
    for layer in ops.layers:
        for name in ("hc_read", "mixer", "shared", "routed", "combine", "hc_write"):
            fn = getattr(layer, name)

            def wrap(*args, _fn=fn, _name=f"{layer.kind}.{name}", **kw):
                t = time.perf_counter()
                out = _fn(*args, **kw)
                ttnn.synchronize_device(ops.model.mesh)
                acc[_name] = acc.get(_name, 0.0) + time.perf_counter() - t
                return out

            setattr(layer, name, wrap)
    ops.profile = acc


if __name__ == "__main__":
    main()
