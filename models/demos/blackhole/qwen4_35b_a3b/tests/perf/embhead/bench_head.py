# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EMBHEAD part B bench (ONE chip, via chips.sh): final mixer + LM-head shard + per-chip greedy candidates.
Real checkpoint weights (final mixer, lm_head vocab shard ``--shard``). Per piece: trace-replay us (median/min over windows) and
PCC / agreement vs the fp32 CPU oracle on the same bf16 inputs. mode=perf: pieces; mode=agree: 256 vectors x all 4 vocab shards,
the per-chip candidates merged with the resolve semantics (also through the resolve kernel on the device)."""

import argparse
import json
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    open_dev,
    oracle_read_write,
    pcc,
    trace_time,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import greedy_tail as gt
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="perf")
ap.add_argument("--shard", type=int, default=2)
ap.add_argument("--mixer", default="p0,p1")
ap.add_argument("--lm", default="bf8")
ap.add_argument("--readers", type=int, default=3)
ap.add_argument("--secs", type=float, default=1.5)
ap.add_argument("--vectors", type=int, default=256)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
dev = open_dev()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"), args=vars(a))
mix_w = load_hc_weights(0, "mixer")
MIX = {"p0": eh.MIXER_P0, "p1": eh.MIXER_P1}
dram = ttnn.DRAM_MEMORY_CONFIG


def up_res(R4, mc=dram):
    return ttnn.from_torch(
        R4.reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
    )


def oracle_hidden(R4):
    block, _, _ = oracle_read_write(mix_w, R4, None)
    return block  # fp32 [32, 2048]


def to_cpu_logits(t):
    return ttnn.to_torch(ttnn.to_memory_config(t, dram)).float().reshape(32, -1)


def unpack(packed_t):
    p = ttnn.to_torch(packed_t).float().reshape(32, -1)
    return p[:, 0], p[:, 1].long()  # value, local id


def head_tail(head, R):
    """mixer -> LM head -> transposed-reduce greedy tail: the whole per-chip tail of a step (packed candidate rows out)."""
    lg = head.logits(R)
    pk = gt.greedy_candidates_transposed(lg)
    ttnn.deallocate(lg)
    return pk


if a.mode == "agree":
    pass

    cfg = eh.CFG
    consts = gt.ResolveConstants(dev, cfg)
    emb_rows = ck.tensor(eh.EMBEDDING_NAME)
    W = [eh.lm_head_shard(ck, s_) for s_ in range(4)]  # bf16 [2048, 62080] per shard
    Wf = torch.cat([w.float() for w in W], dim=1)  # [2048, 248320] fp32
    gen = torch.Generator().manual_seed(1234)
    nb = a.vectors // 32

    def make_set(kind, b):
        """-> (R4 [4,32,2048] bf16 or None, hidden bf16 [32,2048] or None)"""
        if kind == "random_residual":
            return make_residual(1000 + b), None
        if kind == "embedding_residual":  # peaked: real embedding rows of random tokens on all 4 streams
            tok = torch.randint(0, eh.VOCAB, (32,), generator=gen)
            e = emb_rows[tok].float()
            return (torch.stack([e * sc for sc in (1.0, 2.0, 0.5, 4.0)])).bfloat16(), None
        if kind == "random_hidden":  # head only: hidden ~ N(0, 1)
            return None, torch.randn(32, 2048, generator=gen).bfloat16()
        raise ValueError(kind)

    for dn in a.lm.split(","):
        heads = [
            eh.FinalHead(
                dev,
                mix_w if s_ == 0 else None,
                W[s_],
                mixer_opts=MIX[a.mixer.split(",")[0]],
                lm_dtype=dn,
                lm_readers=a.readers,
            )
            for s_ in range(4)
        ]
        for kind in ("random_residual", "embedding_residual", "random_hidden"):
            tot = dict(n=0, agree_fp32=0, agree_bf16=0, gap_small=0, mism=0, tie_aware=0, big_gap_n=0, big_gap_ok=0)
            recall = {k: 0 for k in (1, 2, 4, 8, 16, 32)}
            pccs, res_ok = [], True
            for b in range(nb):
                R4, hid_in = make_set(kind, b)
                if R4 is not None:
                    Rs = up_res(R4, heads[0].mixer.r_mc)
                    hid_t = heads[0].hidden(Rs)
                    ref_h = oracle_hidden(R4)
                else:
                    hid_t = ttnn.from_torch(
                        hid_in.reshape(1, 1, 32, 2048),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=dev,
                        memory_config=dram,
                    )
                    ref_h = hid_in.float()
                L32 = ref_h @ Wf  # [32, 248320] fp32 oracle
                Lb = L32.bfloat16().float()
                packed, dev_logits = [], []
                for s_ in range(4):
                    lg = heads[s_].head(hid_t)
                    dev_logits.append(to_cpu_logits(lg))
                    lg_i = ttnn.to_memory_config(lg, ttnn.L1_MEMORY_CONFIG)
                    pk = gt.greedy_candidates_transposed(lg_i)
                    packed.append(ttnn.to_torch(pk).float().reshape(32, 16))
                    for t in (lg, lg_i, pk):
                        ttnn.deallocate(t)
                DL = torch.cat(dev_logits, dim=1)  # [32, 248320] device bf16 logits
                # host merge with the resolve semantics (lowest chip wins an exact bf16 tie)
                vals = torch.stack([p_[:, 0] for p_ in packed], dim=1) - torch.arange(4) * gt.GREEDY_TIE_BREAK_EPS
                owner = vals.argmax(1)
                ids = torch.stack([p_[:, 1] for p_ in packed], dim=1).gather(1, owner[:, None])[:, 0].long()
                tok = ids + owner * eh.VOCAB_PER_CHIP
                # the same through the device resolve program on the gathered [1,1,32,64] rows
                gathered = ttnn.from_torch(
                    torch.cat(packed, dim=1).reshape(1, 1, 32, 64),
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=dram,
                )
                row = gt.resolve(gathered, consts.tie_break, consts.vocab_starts)
                tok_dev = ttnn.to_torch(row).float().reshape(-1)[:32].long()
                res_ok &= bool(torch.equal(tok_dev, tok))
                # tail == argmax of the device's own bf16 logits (first max), the contract of the tail
                res_ok &= bool(torch.equal(tok, DL.float().argmax(1)))
                ref32 = L32.argmax(1)
                top2 = L32.topk(2, dim=1).values
                gap = top2[:, 0] - top2[:, 1]
                mism = tok != ref32
                tot["n"] += 32
                tot["agree_fp32"] += int((~mism).sum())
                tot["agree_bf16"] += int((tok == Lb.argmax(1)).sum())
                tot["mism"] += int(mism.sum())
                tot["gap_small"] += int(
                    (mism & (gap < top2[:, 0].abs() * 2**-7)).sum()
                )  # flip inside one bf16 ulp of the top logit
                # tie-aware: the device token's oracle logit is within one bf16 ulp of the oracle maximum
                short = top2[:, 0] - L32.gather(1, tok[:, None])[:, 0]
                tot["tie_aware"] += int((short <= top2[:, 0].abs() * 2**-7).sum())
                big = gap >= top2[:, 0].abs() * 2**-6  # oracle margin >= 2 bf16 ulps
                tot["big_gap_n"] += int(big.sum())
                tot["big_gap_ok"] += int((big & ~mism).sum())
                topk_dev = DL.float().topk(32, dim=1).indices
                for k in recall:
                    recall[k] += int((topk_dev[:, :k] == ref32[:, None]).any(1).sum())
                pccs.append(pcc(DL.float(), L32))
                ttnn.deallocate(hid_t)
            n = tot["n"]
            rec(
                ev="agree",
                lm=dn,
                mixer=a.mixer.split(",")[0],
                inputs=kind,
                vectors=n,
                argmax_agree_vs_fp32=round(tot["agree_fp32"] / n, 4),
                argmax_agree_vs_bf16_oracle=round(tot["agree_bf16"] / n, 4),
                argmax_agree_tie_aware_1ulp=round(tot["tie_aware"] / n, 4),
                users_with_margin_ge_2ulp=tot["big_gap_n"],
                agree_on_those=round(tot["big_gap_ok"] / max(1, tot["big_gap_n"]), 4),
                mismatches=tot["mism"],
                mismatches_within_1_bf16_ulp_of_top=tot["gap_small"],
                pcc_logits_min=round(min(pccs), 6),
                recall_at_k={k: round(v / n, 4) for k, v in recall.items()},
                tail_and_resolve_consistent=res_ok,
            )
        for h in heads:
            h.deallocate()
    rec(ev="done")
    ttnn.close_mesh_device(dev)
    raise SystemExit(0)

if a.mode == "perf":
    for dn in a.lm.split(","):
        w_t = eh.lm_head_shard(ck, a.shard)
        for mk in a.mixer.split(","):
            head = eh.FinalHead(dev, mix_w, w_t, mixer_opts=MIX[mk], lm_dtype=dn, lm_readers=a.readers)
            tag = dict(mixer=mk, lm=dn, shard=a.shard, readers=a.readers)
            R4 = make_residual(11)
            R = up_res(R4, head.mixer.r_mc)
            ref_h = oracle_hidden(R4)
            ref_logits = ref_h.bfloat16().float() @ w_t.float()  # same bf16 hidden as the device sees
            ref_logits_fp32 = ref_h @ w_t.float()
            try:
                # --- correctness (>= 2 calls, varying inputs) ---
                for step in range(3):
                    R4 = make_residual(100 + step)
                    Rs = up_res(R4, head.mixer.r_mc)
                    h = head.hidden(Rs)
                    hh = ttnn.to_torch(ttnn.to_memory_config(h, dram)).float().reshape(32, -1)
                    rh = oracle_hidden(R4)
                    lg = head.head(h)
                    got = to_cpu_logits(lg)
                    exp = rh.bfloat16().float() @ w_t.float()
                    rec(
                        ev="pcc",
                        **tag,
                        step=step,
                        pcc_hidden=round(pcc(hh, rh), 6),
                        pcc_logits=round(pcc(got, exp), 6),
                        pcc_logits_vs_fp32=round(pcc(got, rh @ w_t.float()), 6),
                        argmax_agree_vs_bf16hidden=float((got.argmax(1) == exp.argmax(1)).float().mean()),
                        argmax_agree_vs_fp32=float((got.argmax(1) == (rh @ w_t.float()).argmax(1)).float().mean()),
                    )
                    for t in (Rs, h, lg):
                        ttnn.deallocate(t)
                # --- perf pieces ---
                hid = head.hidden(R)
                lg = head.head(hid)
                pieces = {
                    "mixer": lambda: head.hidden(R),
                    "head_linear": lambda: head.head(hid),
                    "mixer+head": lambda: head.logits(R),
                    "mixer+head+tail": lambda: head_tail(head, R),
                }
                for name, fn in pieces.items():
                    t = trace_time(dev, fn, reps=3 if name != "mixer" else 10, secs=a.secs)
                    nb = 2048 * 62080 * {"bf8": 1.0625, "bf4": 0.5625, "bf16": 2.0}[dn]
                    rec(ev="time", **tag, piece=name, bytes=int(nb) if name != "mixer" else None, **t)
                # tail variants on these logits
                tails = {
                    "tail_fused_l1": lambda: gt.greedy_candidates(lg, packed_lanes=gt.PACKED_LANES_ROWS),
                }
                lg_dram = ttnn.to_memory_config(lg, dram)
                tails["tail_fused_dram"] = lambda: gt.greedy_candidates(lg_dram, packed_lanes=gt.PACKED_LANES_ROWS)
                lg_l1i = ttnn.to_memory_config(lg, ttnn.L1_MEMORY_CONFIG)
                tails["tail_tr_from_sharded"] = lambda: gt.greedy_candidates_transposed(lg)
                tails["tail_tr_from_l1_interleaved"] = lambda: gt.greedy_candidates_transposed(lg_l1i)
                tails["tail_tr_from_dram"] = lambda: gt.greedy_candidates_transposed(lg_dram, memory_config=dram)
                tails["tail_composed_dram"] = lambda: gt.greedy_candidates_composed(lg_dram)
                tails["l1_to_dram"] = lambda: ttnn.to_memory_config(lg, dram)
                for name, fn in tails.items():
                    try:
                        t = trace_time(dev, fn, reps=3, secs=a.secs)
                        rec(ev="time", **tag, piece=name, **t)
                    except Exception as e:
                        rec(ev="time", **tag, piece=name, error=str(e)[:300])
                # tail correctness vs oracle on the device logits
                R4 = make_residual(5)
                Rs = up_res(R4, head.mixer.r_mc)
                lgs = head.logits(Rs)
                gotl = to_cpu_logits(lgs)
                for name, fn in (
                    ("fused", lambda: gt.greedy_candidates(lgs, packed_lanes=gt.PACKED_LANES_ROWS)),
                    ("composed", lambda: gt.greedy_candidates_composed(ttnn.to_memory_config(lgs, dram))),
                    ("transposed", lambda: (None, None, gt.greedy_candidates_transposed(lgs))),
                ):
                    vals, idx, packed = fn()
                    v, i = unpack(packed)
                    mx, am = gotl.max(1)
                    rec(
                        ev="tail_check",
                        **tag,
                        tail=name,
                        value_equal=bool(torch.equal(v, mx)),
                        id_equal=bool(torch.equal(i, am)),
                    )
            except Exception as e:
                rec(ev="error", **tag, error=" | ".join(l.strip() for l in str(e).splitlines() if l.strip())[:600])
            head.deallocate()
        del w_t
rec(ev="done")
ttnn.close_mesh_device(dev)
