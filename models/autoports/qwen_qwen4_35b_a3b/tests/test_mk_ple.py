# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PLE stage (layer 1) as one program (tt/mk/ple_stage.py): decode state -> n-gram rows (on device) -> table lookup in
the head-sharded DRAM table -> all-gather of the embedding over the fabric -> key / value projections (bf8) -> glue
(norms, gate, dilated conv with the per-user ring, silu) -> r += PLE out, vs the fp32 goldens (decode_P200_T8
layer_01.pt, 8 decode steps, conv ring from cache_after_prefill carried on device; B users = the golden user):
  rows == golden ple.ngram_rows (exact), emb == golden ple.emb (exact, bf16 table; QWEN4_PLE_FMT=bfp8: == its bfp8
  rounding, tools/blockfloat.quantize_rows16), on all chips; value vs golden
  ple.value, key vs emb @ key_proj.T (pcc); gate vs golden ple.gate; out = r_after - r_in vs golden ple.out (pcc,
  gain); identical on all chips and users; stage end times.
  tools/devjob.sh ple 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_ple.py --B 1 8
"""

import argparse
import gc
import os
import sys
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_gr import set_y, worker_cores, x_landed
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_head import pcc, stage_times
from models.autoports.qwen_qwen4_35b_a3b.tools.blockfloat import quantize_rows16
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, GrWeights, Layout, add_gr_read, add_gr_write
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
PRODUCER = (4, 4)


def host_rows(tok, c0, c1):
    """the device's rule in python (int64, no wrap: products < 2^63) -> 16 global rows"""
    sh2 = PS.EOS if c1 == PS.EOS else c0
    m2 = (tok * PS.MULS[0]) ^ (c1 * PS.MULS[1])
    m3 = m2 ^ (sh2 * PS.MULS[2])
    return m2, m3


def glue_marks(prog, pl):
    """sfpu glue sub-steps (ple_sfpu.hpp marks 20-22; pl.sub = 1): µs from chip 0's first kernel start, max over the
    r cores: BRISC 20 key flat, NCRISC 21 partials sent, TRISC 20 cv0 done, 21 partials done, 22 gate done"""
    m = list(prog.marks().values())[0]
    t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)
    out = {}
    for name, w in (("br_key", 20), ("nc_sent", 32 + 21), ("tr_cv0", 64 + 20), ("tr_part", 64 + 21),
                    ("tr_gate", 64 + 22), ("tr_out", 64 + 23), ("br_gn", 21)):  # fmt: skip
        xs = [int(v[w]) for v in m.values() if int(v[w]) > 0]
        if xs:
            out[name] = round(((max(xs) - t0) & 0xFFFFFFFF) / 1350.0, 1)
    return out


def ring_users(pl, chip=0):
    """the device ring as [9 slots, B, 8192]"""
    lay = pl.stream.lay
    t = ttnn.to_torch(ttnn.get_device_tensors(pl.ring)[chip]).float()
    return torch.stack([lay.from_flat(t[k * lay.NG : (k + 1) * lay.NG], lay.B) for k in range(9)])


def check_inactive(prog, pl, state, stream, B, ids, gold):
    """one more run with user B - 1 inactive (state POS = 0xFFFFFFFF): its 9 ring rows and its state row stay
    bitwise unchanged, the active users' slot-c rows are written (others unchanged), r stays finite"""
    t = 0
    rows = HS.DecodeState.rows([ids[200 + t]] * B, [200 + t] * B, [(ids[198 + t], ids[199 + t])] * B, [0] * B,
                               [0.0] * B, [32] * B, [1.0] * B)  # fmt: skip
    rows[B - 1, HS.S_POS] = 0xFFFFFFFF
    state.set(rows)
    stream.set(gold["stream_in"][t].expand(B, -1))
    before, c = ring_users(pl), PS.read_step(pl)
    prog.run()
    ttnn.synchronize_device(pl.stream.mesh)
    after = ring_users(pl)
    keep = torch.equal(before[:, B - 1], after[:, B - 1])
    others = all(torch.equal(before[k, : B - 1], after[k, : B - 1]) for k in range(9) if k != c)
    written = not torch.equal(before[c, : B - 1], after[c, : B - 1])
    finite = all(bool(torch.isfinite(stream.get(ch)).all()) for ch in range(4))
    st_same = torch.equal(state.get(0)[B - 1], rows[B - 1].to(torch.int64) & 0xFFFFFFFF)
    print(f"B={B} inactive user {B - 1}: ring rows kept {keep}; active slot {c} written {written}, other slots kept "
          f"{others}; state row kept {st_same}; r finite {finite}", flush=True)  # fmt: skip
    return keep and others and written and finite and st_same


def gain(d, g):
    return float((d.double() * g.double()).sum() / (g.double() ** 2).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, nargs="+", default=[1, 8])
    p.add_argument("--wdtype", default="bf8")
    p.add_argument("--ncores", type=int, default=4)
    p.add_argument("--nw", type=int, default=32)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--glue", default="sfpu", choices=["sfpu", "dm"])
    p.add_argument("--tiny", type=int, nargs="+", default=[0], help="MkBuilder(tiny=...) cases: 0 / 1 (TR = B rows)")
    p.add_argument(
        "--gr",
        action="store_true",
        help="+ layer 1's attention GR read / write in the same program, "
        "gated by the PLE (add_gr_read wait=): x vs golden attn_gr.x, r vs golden stream_mid",
    )
    p.add_argument("--sigf", type=int, nargs="+", default=[1], help="silu sigmoid: 0 fp32-accurate, 1 fast (bf16 exp)")
    p.add_argument("--ring", type=int, nargs="+", default=[0], help="add_ple ring_tiles cases (0: off)")
    p.add_argument("--envflag", default=None, help="an environment flag read at build (e.g. QMK_PLE_WT_DRAM) ...")
    p.add_argument("--envvals", nargs="+", default=[None], help="... and its values: one case per value")
    p.add_argument("--both", action="store_true", help="each B standalone, then with the attention GR (one mesh open)")
    args = p.parse_args()
    ck = Checkpoint()
    gold = torch.load(f"{GOLD}/layer_01.pt")
    cache = torch.load(f"{GOLD}/cache_after_prefill/layer_01.pt")
    ids = torch.load(f"{GOLD}/final.pt")["token_ids"]
    w = PS.PleWeights(ck)
    sizes = ck.text("layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", None).tolist()
    offs = ck.text("layers.1.ple.ple_embedding.ngram_heads_offsets", None).tolist()
    ok = True
    for t in range(8):
        tok, c0, c1 = int(ids[200 + t]), int(ids[198 + t]), int(ids[199 + t])
        m2, m3 = host_rows(tok, c0, c1)
        rows = [(m2 if h < 8 else m3) % sizes[h] + offs[h] for h in range(16)]
        if rows != gold["ple.ngram_rows"][t].tolist():
            print(f"host rule FAIL at step {t}")
            ok = False
    print("host n-gram rule vs golden:", "PASS" if ok else "FAIL", flush=True)
    mesh = open_mesh()
    try:
        t0 = time.time()
        table = PS.PleTable(mesh)
        print(f"table upload: {[round(s, 1) for s in table.upload_s]} s per slot, total {time.time() - t0:.0f} s",
              flush=True)  # fmt: skip
        cases = [(B, g, f, ty, rg, ev) for ev in args.envvals for B in args.B for g in ([False, True] if args.both else [args.gr]) for f in args.sigf
                 for ty in args.tiny for rg in args.ring]  # fmt: skip
        for B, with_gr, sigf, tiny, ring, ev in cases:
            if args.envflag and ev is not None:
                os.environ[args.envflag] = ev
                print(f"=== {args.envflag}={ev}", flush=True)
            b = MkBuilder(mesh, batch=B, probe=True, tiny=bool(tiny))
            lanes = [tuple(l) for l in DEFAULT_LANES]
            workers = worker_cores(b, [PRODUCER] + lanes)
            stream = GrStream(mesh, B, workers[: Layout(B).NG])
            state = HS.DecodeState(mesh)
            pl = PS.add_ple(b, table, state, PRODUCER, workers[args.nw : args.nw + args.ncores], workers[: args.nw],
                            stream, w, wdtype=args.wdtype, glue=args.glue, ring_tiles=ring or None,
                            gate_debug=True)  # fmt: skip
            pl.sigf = sigf
            print(f"--- B={B} gr={with_gr} sigf={sigf} tiny={tiny} ring={ring} (TR {b.tr})", flush=True)
            pl.sub = int(not with_gr)  # glue sub-step marks (slots 20-22; the GR stages use 24-31)
            if with_gr:
                ybuf = b.l1_sharded(stream.cores, [1, 64 * 16 * B], "u32")
                wg = GrWeights.from_checkpoint(ck, "layers.1.attn_hyper_connection.")
                rd = add_gr_read(b, "attn", stream, wg, wait=(pl.done_key, pl.done_target))
                add_gr_write(b, rd, y=ybuf)
            try:
                prog = b.build()
            except RuntimeError as ex:  # e.g. L1: report and go on with the next case
                print(f"B={B} gr={with_gr} sigf={sigf}: BUILD FAILED: {str(ex).splitlines()[0][:300]}", flush=True)
                ok = False
                del pl, b, stream, state
                gc.collect()
                continue
            print(f"B={B} weight ring {getattr(b, 'ring_fit', None)}", flush=True)
            PS.set_ring(pl, [PS.ring_rows(cache["ple.conv_state"], 200)] * B, pos=200)
            worst = dict(out_pcc=1.0, out_gain=0.0, gate=0.0, val=1.0, key=1.0)
            for t in range(args.steps):
                rows = HS.DecodeState.rows([ids[200 + t]] * B, [200 + t] * B, [(ids[198 + t], ids[199 + t])] * B,
                                           [0] * B, [0.0] * B, [32] * B, [1.0] * B)  # fmt: skip
                state.set(rows)
                r_in = gold["stream_in"][t]
                stream.set(r_in.expand(B, -1))
                if with_gr:
                    set_y(mesh, ybuf, gold["gdn.y"][t].expand(B, -1), stream.lay.NG)
                prog.run()
                ttnn.synchronize_device(mesh)
                g_rows = gold["ple.ngram_rows"][t]
                for c in range(4):
                    r = PS.read_rows(pl, B, c)
                    if not torch.equal(r, g_rows[4 * c : 4 * c + 4].expand(B, -1)):
                        print(f"  FAIL t{t} chip {c} rows {r[0].tolist()} vs {g_rows[4 * c : 4 * c + 4].tolist()}")
                        ok = False
                    e = PS.read_emb(pl, B, c)
                    ge = gold["ple.emb"][t]
                    if table.bfp8:  # the bfp8 table's values: exactly the precision study's emulation
                        ge = quantize_rows16(ge.reshape(1, -1), 7).reshape(ge.shape)
                    if not torch.equal(e, ge.expand(B, -1)):
                        print(f"  FAIL t{t} chip {c} emb: max|err| {float((e - ge).abs().max())}")
                        ok = False
                if with_gr:
                    xd, _ = x_landed(b, B)
                    px = min(pcc(xd[u], gold["attn_gr.x"][t]) for u in range(B))
                    mids = [stream.get(c) for c in range(4)]
                    pm = min(pcc(mids[0][u], gold["stream_mid"][t]) for u in range(B))
                    same = all(torch.equal(mids[0], m) for m in mids[1:])
                    print(f"B={B} t={t} (PLE + attn GR): x pcc {px:.6f}; stream_mid pcc {pm:.6f}; chips equal {same}",
                          flush=True)  # fmt: skip
                    ok &= px > 0.999 and pm > 0.999 and same
                    continue
                key, val = PS.read_kv(pl, B, 0)
                outs = []
                for c in range(4):
                    outs.append(stream.get(c) - r_in)
                same = all(torch.equal(outs[0], o) for o in outs[1:])
                gate = PS.read_gate(pl, B, 0)
                out = outs[0]
                go = gold["ple.out"][t]
                po = min(pcc(out[u], go) for u in range(B))
                ga = max(abs(gain(out[u], go) - 1) for u in range(B))
                gm = float((gate - gold["ple.gate"][t]).abs().max())
                pv = min(pcc(val[u], gold["ple.value"][t]) for u in range(B))
                pk = min(pcc(key[u], gold["ple.emb"][t] @ w.key_proj.T) for u in range(B))
                bsame = all(torch.equal(out[0], out[u]) for u in range(B))
                print(f"B={B} t={t}: out pcc {po:.6f} |gain-1| {ga:.2e} max|err| {float((out - go).abs().max()):.2e}; "
                      f"gate max|err| {gm:.2e}; value pcc {pv:.6f}; key pcc {pk:.6f}; chips equal {same}; users equal "
                      f"{bsame}", flush=True)  # fmt: skip
                ok &= same and bsame and po > 0.999 and pv > 0.999 and pk > 0.999
                worst = dict(out_pcc=min(worst["out_pcc"], po), out_gain=max(worst["out_gain"], ga),
                             gate=max(worst["gate"], gm), val=min(worst["val"], pv), key=min(worst["key"], pk))  # fmt: skip
            print(f"B={B} worst over steps: {worst}", flush=True)
            if not with_gr and B > 1 and args.glue == "sfpu":
                ok &= check_inactive(prog, pl, state, stream, B, ids, gold)
            for _ in range(3):
                prog.run()
            ttnn.synchronize_device(mesh)
            print(f"B={B} stage ends (µs):", " ".join(f"{n} {t:.1f}" for n, t in stage_times(prog)), flush=True)
            if args.glue == "dm":
                print(f"B={B} glue profile worker 0 (µs; BRISC, NCRISC: r reads, p1 math, agg wait, ring reads, p3 math, "
                      f"writes): {PS.read_glue_prof(pl)}", flush=True)  # fmt: skip
            else:
                print(f"B={B} glue sub-marks (µs):", glue_marks(prog, pl), flush=True)
            del prog, pl, b, stream, state  # free this case's L1 tensors before the next case allocates
            if with_gr:
                del rd, ybuf
            gc.collect()
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
