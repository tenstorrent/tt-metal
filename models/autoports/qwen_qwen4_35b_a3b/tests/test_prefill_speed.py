# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill speed: seconds and FPU utilization (tools/roofline.py floor) of a whole-model prefill of --len tokens in
chunks of --chunk, optionally starting at an existing context (--ctx: a first prefill of ctx tokens, then the timed
suffix), plus a per-stage breakdown (--prof: device sync at stage boundaries, so its total is above the plain run).

  tools/devjob.sh pf_speed 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_speed.py --len 4096
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from models.autoports.qwen_qwen4_35b_a3b.tools.roofline import prefill_tiles  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"


def floor_s(n, fid_cycles=32):
    return prefill_tiles(n) * fid_cycles / (110 * 1350e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--cmp-opt", default="", help="k=v (qsa.k=v: a QsaPrefill attribute): after timing, rerun with this Opts change; last-token logits "
                    "must be bitwise equal (prints PASS / FAIL)")  # fmt: skip
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--opcount", action="store_true", help="after timing, one run counting the ttnn calls by name "
                    "(module-level ttnn.* functions wrapped for that run)")  # fmt: skip
    ap.add_argument("--cmp-desc", action="store_true", help="after timing, rerun with QWEN4_PF_DESC_CACHE flipped; "
                    "last-token logits must be bitwise equal (prints PASS / FAIL)")  # fmt: skip
    ap.add_argument("--cprofile", action="store_true", help="after timing, one run under cProfile: host time per "
                    "function (is the short prefill host-bound? time blocked in reads / syncs vs dispatch)")  # fmt: skip
    ap.add_argument("--buckets", action="store_true", help="served prefill buckets (gen_core.PREFILL_BUCKETS: Sp)")
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--text-src",
        default="",
        help="prompt = this checkout's .md / models .py files tokenized (real text, "
        "as tools/long_request.py) instead of the repeated golden prompt",
    )
    ap.add_argument("--qsa", default="device", choices=["torch", "device"])
    ap.add_argument("--no-xrm", action="store_true", help="experts kernel x rows from a gathered copy")
    ap.add_argument("--gr-tail", action="store_true", help="(default now)")
    ap.add_argument("--gr-norm-w", action="store_true", help="GR norms with the scale as the rms_norm weight")
    ap.add_argument("--route-host", action="store_true", help="top-8 routing on host (default: device ttnn.topk fp32)")
    ap.add_argument(
        "--no-inject-kernel", action="store_true", help="inject as ttnn slices + mul + add (default: pf_inj kernel)"
    )
    ap.add_argument("--items-dram", action="store_true", help="experts kernel item lists from a DRAM table")
    ap.add_argument("--ple", default="host", choices=["host", "dev"], help="n-gram lookup: host memmap or device table")
    a = ap.parse_args()
    base = json.load(open(os.path.join(GOLD, "index.json")))["token_ids"]
    n = a.ctx + a.len
    ids = torch.tensor((base * (n // len(base) + 1))[:n])
    if a.text_src:
        import glob

        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(sorted(glob.glob("/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/"
                                                   "tokenizer-compat/tokenizer.json"))[-1])  # fmt: skip
        tt_ids = []
        for f in sorted(glob.glob(f"{a.text_src}/**/*.md", recursive=True)) + sorted(
            glob.glob(f"{a.text_src}/models/**/*.py", recursive=True)
        ):
            t = open(f, errors="ignore").read()
            if t.strip():
                tt_ids += tok.encode(
                    f"\n\n===== file {os.path.relpath(f, a.text_src)} =====\n{t}", add_special_tokens=False
                ).ids
            if len(tt_ids) >= n:
                break
        assert len(tt_ids) >= n, (len(tt_ids), n)
        ids = torch.tensor(tt_ids[:n])
    mesh = open_mesh()
    res = dict(len=a.len, chunk=a.chunk, ctx=a.ctx, layers=a.layers)
    try:
        t0 = time.time()
        qsa = None
        if a.qsa == "device":
            from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
            from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

            qls = [L for L in range(a.layers) if L in PF.QSA_LAYERS]
            st = DeviceState(mesh, B=1, max_ctx=n + 128, layers=qls)
            qsa = QsaPrefill(mesh, st, layers=qls) if qls else None
        ple_dev = None
        if a.ple == "dev" and a.layers > PF.PLE_LAYER:
            from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ple import CompactPleTable
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import model

            M = model()
            cfg = M.Cfg()
            ck = Checkpoint()
            lw = ck.layer(PF.PLE_LAYER)
            eos = torch.full((2,), cfg.eos, dtype=torch.long)
            rows = torch.cat([M.ngram_ids(cfg, ids, eos, lw), M.ngram_ids(cfg, ids[a.ctx :], eos, lw)])
            ple_dev = CompactPleTable(mesh, ck.ngram_table(), rows)
        res["ple"] = a.ple
        pf = PF.Prefill(
            mesh,
            layers=range(a.layers),
            head=a.layers == 40,
            qsa=qsa,
            ple_dev=ple_dev,
            buckets=__import__("models.autoports.qwen_qwen4_35b_a3b.tt.gen_core", fromlist=["x"]).PREFILL_BUCKETS
            if a.buckets
            else None,
            opts=PF.Opts(
                xp_xrm=not a.no_xrm,
                inject_kernel=not a.no_inject_kernel,
                route_dev=not a.route_host,
                gr_norm_w=a.gr_norm_w,
            ),
        )
        res["load_s"] = time.time() - t0
        for rep in range(a.reps + 1):  # rep 0 compiles
            carry = None
            if a.ctx:
                carry, _ = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)
            pf.timing = {}
            t0 = time.time()
            carry, lg = pf.run(ids[a.ctx :], carry=carry, chunk=a.chunk)
            dt = time.time() - t0
            print(f"rep {rep}: {dt:.3f} s  chunks {pf.timing['chunks']}")
        res["s"] = dt
        fl = floor_s(a.len) * a.layers / 40
        res["floor_s"] = fl
        res["util"] = fl / dt
        res["tok_s"] = a.len / dt
        print(f"len {a.len} ctx {a.ctx} chunk {a.chunk}: {dt:.3f} s, {a.len / dt:.0f} tok/s, floor {fl:.4f} s, "
              f"FPU util {fl / dt:.4f}")  # fmt: skip
        from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc

        print(f"pf_desc cache {'on' if pf_desc.ENABLED else 'off'}: {pf_desc.stats} entries {len(pf_desc._C)}")
        if a.cmp_desc:
            pf_desc.ENABLED = not pf_desc.ENABLED
            carry2 = None
            if a.ctx:
                carry2, _ = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)
            t0 = time.time()
            carry2, lg2 = pf.run(ids[a.ctx :], carry=carry2, chunk=a.chunk)
            t2 = time.time() - t0
            pf_desc.ENABLED = not pf_desc.ENABLED
            same = torch.equal(lg.float(), lg2.float())
            res["cmp_desc"] = dict(equal=same, s_flipped=t2)
            print(f"cmp-desc (cache flipped to {not pf_desc.ENABLED}, {t2:.3f} s): last-token logits bitwise equal "
                  f"{same} (max |d| {(lg.float() - lg2.float()).abs().max().item():.3g})")  # fmt: skip
            print("PASS" if same else "FAIL", flush=True)
        if a.cmp_opt:
            k, v = a.cmp_opt.split("=")
            obj, kk = (qsa, k[4:]) if k.startswith("qsa.") else (pf.o, k)  # qsa.<attr>: a QsaPrefill switch
            old = getattr(obj, kk)
            setattr(obj, kk, PF.opt_value(old, v))
            carry2 = None
            if a.ctx:
                carry2, _ = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)
            carry2, lg2 = pf.run(ids[a.ctx :], carry=carry2, chunk=a.chunk)
            setattr(obj, kk, old)
            same = torch.equal(lg.float(), lg2.float())
            res["cmp_opt"] = dict(opt=a.cmp_opt, equal=same)
            print(f"cmp-opt {a.cmp_opt} vs {k}={old}: last-token logits bitwise equal {same} "
                  f"(max |d| {(lg.float() - lg2.float()).abs().max().item():.3g})")  # fmt: skip
            print("PASS" if same else "FAIL", flush=True)
        if a.opcount:
            import collections

            import ttnn

            cnt, tms, saved = collections.Counter(), collections.Counter(), {}
            for mod, pre in (
                (ttnn, "ttnn."),
                (ttnn.transformer, "ttnn.transformer."),
                (ttnn.experimental, "ttnn.experimental."),
            ):
                for nm in dir(mod):
                    f = getattr(mod, nm, None)
                    if nm.startswith("_") or not callable(f) or isinstance(f, type):
                        continue

                    def wr(*args, _f=f, _n=pre + nm, **kw):
                        cnt[_n] += 1
                        t0_ = time.perf_counter()
                        try:
                            return _f(*args, **kw)
                        finally:
                            tms[_n] += time.perf_counter() - t0_

                    saved[(mod, nm)] = f
                    try:
                        setattr(mod, nm, wr)
                    except Exception:  # noqa: BLE001
                        saved.pop((mod, nm))
            try:
                pf.run(ids[a.ctx :], chunk=a.chunk)
            finally:
                for (mod, nm), f in saved.items():
                    setattr(mod, nm, f)
            # host time per op name (wall around the call, nested calls counted in both; the device runs async)
            print(f"opcount total {sum(cnt.values())} calls")
            for k, v in tms.most_common(40):
                print(f"opcount {k} n {cnt[k]} ms {v * 1e3:.1f} us/call {v * 1e6 / cnt[k]:.1f}")
        if a.cprofile:
            import cProfile
            import pstats

            cp = cProfile.Profile()
            t0 = time.time()
            cp.enable()
            pf.run(ids[a.ctx :], chunk=a.chunk)
            cp.disable()
            ct = time.time() - t0
            st = pstats.Stats(cp)
            print(f"cprofile run {ct:.3f} s (wall, profiler on)")
            # blocked on the device: reads / syncs / topk readbacks (C functions whose names say so)
            blk = {
                k: v
                for k, v in st.stats.items()
                if any(w in k[2] for w in ("to_torch", "synchronize", "from_device", "read_", "Event", "wait"))
            }
            print("cprofile blocked (tottime s): " + ", ".join(f"{k[2]} {v[2]:.3f} x{v[1]}" for k, v in
                  sorted(blk.items(), key=lambda kv: -kv[1][2])[:8]))  # fmt: skip
            for key, n in (("tottime", 30), ("cumulative", 40)):
                st.sort_stats(key).print_stats(n)
        if a.prof:
            pf.prof = True
            pf.prof_t = {}
            pf._t_last = time.perf_counter()
            if qsa is not None:  # QSA sections (synchronized; inside the "qsa" stage)
                qsa.prof = {}
            t0 = time.time()
            carry, _ = pf.run(ids[a.ctx :] if not a.ctx else ids[a.ctx :], chunk=a.chunk)
            pt = time.time() - t0
            res["prof"] = pf.prof_t
            res["prof_total"] = pt
            print(f"profiled run {pt:.3f} s: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(pf.prof_t.items(),
                                                                                           key=lambda kv: -kv[1])))  # fmt: skip
            if qsa is not None and qsa.prof:
                res["qsa_prof"] = qsa.prof
                print(
                    "qsa sections: "
                    + ", ".join(f"{k} {v:.3f}" for k, v in sorted(qsa.prof.items(), key=lambda kv: -kv[1]))
                )
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
