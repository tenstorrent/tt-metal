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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as drv  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4, sp4_dev  # noqa: E402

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


def lane_tokens(tok: int, lane: int) -> torch.Tensor:
    t = torch.zeros(LANE_USERS, dtype=torch.int64)
    t[lane] = int(tok)
    return t


def follow(model, first: int, lane: int, steps: int, io, devices: int, tap: bool = False):
    """Greedy continuation of ONE lane (the others feed 0): tokens + the lane's R tap after every step (+ the residual of every sub-block of the first step)."""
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
        tok = int(r.tokens[lane])
        toks.append(tok)
        taps.append(io.read(model.R_head, 0).float().reshape(4, -1, 2048)[:, lane].clone())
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
    ap.add_argument("--text", action="store_true", help="real-text prompt (doc paragraphs) instead of random token ids")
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
        ops = sp4_dev.Sp4Ops(model, io, getattr(model.parts, "ple_pf", None))
        seams = sp4_dev.MeshSeams(io, model)
        backend = sp4.Sp4Backend([ops], devices=k, resolve_mesh=seams)
        ple = sp4_dev.PleRowsAdapter(model.parts.ple_host.table) if ops.ple is not None else None
        eos = int(model.parts.ple_host.table.eos) if model.parts.ple_host is not None else 0
        ltypes = [CFG.layer_types[i] if i in layer_ids else "skip" for i in range(CFG.num_hidden_layers)]
        driver = drv.PrefillDriver(
            backend, drv.SlotTable(LANE_USERS, 8192, 2), layer_types=ltypes, chunk=a.chunk, ple=ple, eos_token_id=eos
        )
        ns = [int(x) for x in str(a.n).split(",")]
        nmax = max(ns)
        assert not a.tap_resid or len(ns) == 1, "--tap-resid needs a single --n"
        prompt_full = prompt_tokens(
            nmax, a.seed, a.text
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
                snaps, firsts = {}, {}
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
                sn = snaps[nmax] = snap(nmax)
                firsts[nmax] = tok
                resid = None
                if a.tap_resid:  # before the follow-up steps overwrite the tapped tensors
                    resid = {kk: _row(io.read(v, 0), lane) for kk, v in tap_o.items()}
                    tap_o.clear()
                    for layer in model.layers:
                        del layer.__dict__["hc_write"]
                toks, taps, resid_f = follow(model, tok, lane, a.follow, io, k, tap=a.tap_resid)
                oracle = dict(
                    snaps=snaps, firsts=firsts, snap=sn, first=tok, follow=toks, taps=taps, secs=time.time() - t0
                )
                if resid is not None:
                    oracle["resid"], oracle["resid_f"] = resid, resid_f
                cpath.parent.mkdir(parents=True, exist_ok=True)
                torch.save(oracle, cpath)
                rec(ev="oracle", firsts=firsts, follow=toks, secs=round(oracle["secs"], 1))
            oracle.setdefault("snaps", {nmax: oracle["snap"]})  # caches of the single-n format
            oracle.setdefault("firsts", {nmax: oracle["first"]})
        # ------------------------------------------------------------------------------------------------ SP4 prefill
        if a.profile:
            _install_profile(ops, rec)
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
                rec(ev="contract", n_req=n, ok=summ["ok"], kinds=summ["kinds"], missing=summ["missing"],
                    first_ok=res.first_token == oracle["firsts"][n], prefill_first=res.first_token, oracle_first=oracle["firsts"][n])  # fmt: skip
                worst = sorted(((v.get("pcc", 1.0), kk) for kk, v in rep["items"].items()))[:12]
                rec(ev="worst", n_req=n, items=[(round(p, 6), kk) for p, kk in worst])
                if last:
                    # teacher-forced: the oracle's first token feeds both continuations (a random prompt has near-tied logits: the argmax may differ
                    # and would make the two continuations incomparable although the states agree)
                    toks, taps, resid_f = follow(model, oracle["first"], lane, a.follow, io, k, tap=a.tap_resid)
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
                    rec(
                        ev="follow",
                        n_req=n,
                        tokens=toks,
                        oracle=oracle["follow"],
                        same=same,
                        n_same=sum(same),
                        tap_pcc=tap_pcc,
                    )
            elif last:
                toks, _, _ = follow(model, res.first_token, lane, a.follow, io, k)
                rec(ev="follow", n_req=n, tokens=toks)
            driver.release("r0")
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
