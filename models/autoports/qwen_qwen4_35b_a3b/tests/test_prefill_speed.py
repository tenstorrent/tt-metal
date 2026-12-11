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
    ap.add_argument("--snap", type=int, default=0, help="lever 2 check: after timing, the suffix as a split run (M "
                    "tokens, then the rest) vs one run with Prefill.snap_at = M; compares the state at M, the final "
                    "state and the logits (max |d|), times both")  # fmt: skip
    ap.add_argument(
        "--leak-check",
        type=int,
        nargs="*",
        default=None,
        help="after timing: prefills of these lengths (new S values), device bytes allocated before / "
        "after each (the served generator's per-call leak check: DRAM must not grow without a compile)",
    )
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
            if k.startswith("gr."):  # gr.<attr>: a tt/prefill_gr.py module global (UPC)
                from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_gr

                obj, kk = prefill_gr, k[3:]
            if k.startswith("xp."):  # xp.<attr>: a tt/prefill_xp.py module global (XP_ROT)
                from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_xp

                obj, kk = prefill_xp, k[3:]
            if k.startswith("qp."):  # qp.<attr>: a tt/qsa_prefill.py module global (PRO_ITEMS)
                from models.autoports.qwen_qwen4_35b_a3b.tt import qsa_prefill as qp_mod

                obj, kk = qp_mod, k[3:]
            if k.startswith("pf."):  # pf.<attr>: a Prefill attribute (pf.buckets=128;256;512;...: a bucket set)
                obj, kk = pf, k[3:]
            old = getattr(obj, kk)
            setattr(obj, kk, tuple(int(x) for x in v.split(";")) if ";" in v else PF.opt_value(old, v))
            carry2 = None
            if a.ctx:
                carry2, _ = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)
            carry2, lg2 = pf.run(ids[a.ctx :], carry=carry2, chunk=a.chunk)
            setattr(obj, kk, old)
            same = torch.equal(lg.float(), lg2.float())

            def _st(c):  # the carried state: every GDN layer's S / conv hist (all chips), the PLE conv carry
                import ttnn as tn

                xs = []
                for L in sorted(c.gdn):
                    for nm in ("S", "hist"):
                        xs += [tn.to_torch(d).float().reshape(-1) for d in tn.get_device_tensors(c.gdn[L][nm])]
                if c.ple_conv is not None:
                    xs.append(c.ple_conv.float().reshape(-1))
                return torch.cat(xs) if xs else torch.zeros(0)

            sa, sb = _st(carry), _st(carry2)
            st_same = sa.shape == sb.shape and torch.equal(sa, sb)
            print(f"cmp-opt state (GDN S / hist, PLE conv; {sa.numel()} words): bitwise equal {st_same}"
                  + ("" if st_same or sa.shape != sb.shape else f" ({int((sa != sb).sum())} differ)"))  # fmt: skip
            same = same and st_same
            res["cmp_opt"] = dict(opt=a.cmp_opt, equal=same)
            print(f"cmp-opt {a.cmp_opt} vs {k}={old}: last-token logits bitwise equal {same} "
                  f"(max |d| {(lg.float() - lg2.float()).abs().max().item():.3g})")  # fmt: skip
            print("PASS" if same else "FAIL", flush=True)
        if a.snap:
            import ttnn as tn

            def _stx(c):
                xs = {}
                for L in sorted(c.gdn):
                    for nm in ("S", "hist"):
                        xs[f"{L}.{nm}"] = torch.cat([tn.to_torch(d).float().reshape(-1)
                                                     for d in tn.get_device_tensors(c.gdn[L][nm])])  # fmt: skip
                if c.ple_conv is not None:
                    xs["ple_conv"] = c.ple_conv.float().reshape(-1)
                    xs["ple_ctx"] = c.ple_ctx.float().reshape(-1)
                return xs

            def _cmp(nm, x, y):
                worst = max(x, key=lambda k: (x[k] - y[k]).abs().max().item())
                d = (x[worst] - y[worst]).abs().max().item()
                rel = d / max(1e-30, x[worst].abs().max().item())
                neq = sum(not torch.equal(x[k], y[k]) for k in x)
                print(f"snap {nm}: {neq} / {len(x)} tensors differ; worst {worst} max |d| {d:.3g} (rel {rel:.3g})")
                return neq

            M = a.snap
            for rp in range(2):  # rp 0 compiles the new shapes
                c1 = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)[0] if a.ctx else None
                t0 = time.time()
                c1, _ = pf.run(ids[a.ctx : a.ctx + M], carry=c1, chunk=a.chunk, logits=False)
                tn.synchronize_device(mesh)
                tsa = time.time() - t0
                sa_m = _stx(c1)
                t0 = time.time()
                c1, lga = pf.run(ids[a.ctx + M :], carry=c1, chunk=a.chunk)
                tsa += time.time() - t0
                sa_f = _stx(c1)
                c2 = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)[0] if a.ctx else None
                pf.snap_at = M
                t0 = time.time()
                c2, lgb = pf.run(ids[a.ctx :], carry=c2, chunk=a.chunk)
                tsb = time.time() - t0
                sc, pf.snap_carry = pf.snap_carry, None
                print(f"snap rep {rp}: split {tsa:.3f} s (incl. state read at M), one run + snapshot {tsb:.3f} s")
            assert sc is not None, "no snapshot taken"
            sb_m, sb_f = _stx(sc), _stx(c2)
            n1, n2 = _cmp("state at M", sa_m, sb_m), _cmp("final state", sa_f, sb_f)
            ld = (lga.float() - lgb.float()).abs().max().item()
            print(f"snap logits max |d| {ld:.3g}, argmax {int(lga.float().argmax())} / {int(lgb.float().argmax())}")
            res["snap"] = dict(M=M, split_s=tsa, one_s=tsb, neq_m=n1, neq_f=n2, logit_d=ld)
        if a.leak_check is not None:
            import ttnn
            from models.autoports.qwen_qwen4_35b_a3b.tt.generator import _alloc_bytes

            ttnn.synchronize_device(mesh)
            prev, pcp = _alloc_bytes(mesh), mesh.num_program_cache_entries()
            for n_ in a.leak_check:
                pf.run(ids[:n_], chunk=a.chunk)
                ttnn.synchronize_device(mesh)
                now, pcn = _alloc_bytes(mesh), mesh.num_program_cache_entries()
                print(f"leak-check len {n_}: (DRAM, L1, L1_SMALL) grew {tuple(x - y for x, y in zip(now, prev))} B, "
                      f"new programs {pcn - pcp}", flush=True)  # fmt: skip
                prev, pcp = now, pcn
        if a.opcount:
            import collections

            import ttnn

            cnt, tms, saved = collections.Counter(), collections.Counter(), {}
            gsite = collections.Counter()
            seq, depth, cur = [], [0], [None]  # QWEN4_OPSEQ=1: top-level ttnn calls in order, per layer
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
                        if depth[0] == 0 and cur[0] is not None:
                            import sys

                            g1 = sys._getframe(1)
                            seq.append((cur[0], _n, f"{g1.f_code.co_name}:{g1.f_lineno}"))
                        depth[0] += 1
                        if _n in (
                            "ttnn.generic_op",
                            "ttnn.to_torch",
                            "ttnn.from_torch",
                            "ttnn.to_device",
                            "ttnn.event_synchronize",
                        ):  # by caller (file:function, two frames: helper and its user)
                            import sys

                            f1, f2 = sys._getframe(1), sys._getframe(2)
                            site = (f"{os.path.basename(f1.f_code.co_filename)}:{f1.f_code.co_name}"
                                    f"<{f2.f_code.co_name}")  # fmt: skip
                            gsite[_n.split(".")[-1] + " " + site] += 1
                        t0_ = time.perf_counter()
                        try:
                            return _f(*args, **kw)
                        finally:
                            depth[0] -= 1
                            tms[_n] += time.perf_counter() - t0_

                    saved[(mod, nm)] = f
                    try:
                        setattr(mod, nm, wr)
                    except Exception:  # noqa: BLE001
                        saved.pop((mod, nm))
            layer0 = pf.layer

            def layer_w(L, *args_, **kw_):
                cur[0] = L
                try:
                    return layer0(L, *args_, **kw_)
                finally:
                    cur[0] = None

            if os.environ.get("QWEN4_OPSEQ") == "1":
                pf.layer = layer_w
            try:
                pf.run(ids[a.ctx :], chunk=a.chunk)
            finally:
                for (mod, nm), f in saved.items():
                    setattr(mod, nm, f)
                pf.layer = layer0
            for i, (L, n_, site) in enumerate(seq):
                print(f"opseq L {L} {n_} {site}")
            # host time per op name (wall around the call, nested calls counted in both; the device runs async)
            print(f"opcount total {sum(cnt.values())} calls")
            for k, v in tms.most_common(40):
                print(f"opcount {k} n {cnt[k]} ms {v * 1e3:.1f} us/call {v * 1e6 / cnt[k]:.1f}")
            for k, v in gsite.most_common(60):
                print(f"opcount site {k} n {v}")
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
            pcarry = None
            if a.ctx:  # the prefix (unprofiled), then the suffix chunk profiled on top of it
                pcarry, _ = pf.run(ids[: a.ctx], chunk=a.chunk, logits=False)
                import ttnn as tn_

                tn_.synchronize_device(mesh)
            pf.prof = True
            pf.prof_t = {}
            pf._t_last = time.perf_counter()
            if qsa is not None:  # QSA sections (synchronized; inside the "qsa" stage)
                qsa.prof = {}
            t0 = time.time()
            carry, _ = pf.run(ids[a.ctx :], carry=pcarry, chunk=a.chunk)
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
