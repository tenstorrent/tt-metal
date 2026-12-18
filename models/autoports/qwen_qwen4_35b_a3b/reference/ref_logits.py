#!/usr/bin/env python3
"""fp32 reference logits for accuracy measurement (KL / top-1 vs TT).

Short mode (teacher forcing on fixed token files):
    python ref_logits.py short accuracy_texts/*.json --out accuracy_texts/ref
  For each token file (json: {"name", "tokens", "score_mask"?}) runs one-shot
  (or --chunk N chunked) prefill and saves <out>/<name>.pt with, per position t
  (the distribution predicting token t+1):
    topk_ids [T,K] int32, topk_logprobs [T,K] fp32 (K=256 default),
    lse [T] fp32 (logsumexp of raw logits), entropy [T] fp32, argmax [T] int32,
    tokens [T] int64, score_mask (copied if present).

Long mode (served-style chunked prefill + decode at long context):
    python ref_logits.py long accuracy_texts/long_32k.json --out accuracy_texts/ref_long \
        --prompt-len 32768 --chunk 2048 --decode 200 --sample-every 128
  Chunked prefill of the first prompt-len tokens (chunk 2048), logits at sampled
  prefill positions (every N-th + last 64), then `--decode` decode steps. If the
  token file has more tokens than prompt-len they are teacher-forced; otherwise
  the fp32 greedy (argmax) token is fed back and recorded. Saves the same stats
  for prefill samples and decode steps, full fp32 logits for decode steps, and
  the generated tokens. Progress / throughput in the log; partial results are
  written after every chunk so the run can be inspected while it goes.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Qwen4Ref  # noqa: E402


def stats(logits, K):
    lp = torch.log_softmax(logits.float(), -1)
    lse = torch.logsumexp(logits.float(), -1)
    ent = -(lp.exp() * lp).sum(-1)
    v, i = lp.topk(K, -1)
    return dict(
        topk_ids=i.to(torch.int32), topk_logprobs=v, lse=lse, entropy=ent, argmax=logits.argmax(-1).to(torch.int32)
    )


def cat_stats(lst):
    if not lst:
        return {}
    return {k: torch.cat([d[k] for d in lst], 0) for k in lst[0]}


def short(args):
    m = Qwen4Ref(threads=args.threads)
    os.makedirs(args.out, exist_ok=True)
    for f in args.files:
        d = json.load(open(f))
        toks = torch.tensor(d["tokens"])
        t0 = time.time()
        st = m.new_state()
        res = []
        step = args.chunk or toks.numel()
        for s in range(0, toks.numel(), step):
            lg = m.forward(toks[s : s + step], st)
            res.append(stats(lg, args.k))
        r = cat_stats(res)
        r["tokens"] = toks
        if "score_mask" in d:
            r["score_mask"] = torch.tensor(d["score_mask"], dtype=torch.bool)
        r["meta"] = dict(
            name=d["name"],
            n=toks.numel(),
            chunk=args.chunk,
            k=args.k,
            seconds=time.time() - t0,
            note="row t = distribution of token t+1",
        )
        torch.save(r, os.path.join(args.out, d["name"] + ".pt"))
        print(
            f"{d['name']}: {toks.numel()} tok in {time.time()-t0:.1f}s "
            f"({(time.time()-t0)/toks.numel()*1000:.0f} ms/tok) "
            f"mean entropy {r['entropy'].mean():.3f}",
            flush=True,
        )


def long(args):
    m = Qwen4Ref(threads=args.threads)
    os.makedirs(args.out, exist_ok=True)
    d = json.load(open(args.files[0]))
    toks = torch.tensor(d["tokens"])
    P = args.prompt_len
    assert toks.numel() >= P, (toks.numel(), P)
    st = m.new_state()
    samp, samp_pos = [], []
    t_start = time.time()
    out_path = os.path.join(args.out, d["name"] + "_long.pt")

    def save(extra):
        r = dict(prefill=cat_stats(samp), prefill_positions=torch.tensor(samp_pos, dtype=torch.long))
        r.update(extra)
        r["meta"] = dict(
            name=d["name"],
            prompt_len=P,
            chunk=args.chunk,
            k=args.k,
            sample_every=args.sample_every,
            elapsed_s=time.time() - t_start,
            note="stats row at position p = distribution of token p+1",
        )
        torch.save(r, out_path + ".tmp")
        os.replace(out_path + ".tmp", out_path)

    for s in range(0, P, args.chunk):
        e = min(P, s + args.chunk)
        rel = [p - s for p in range(s, e) if (p % args.sample_every == args.sample_every - 1) or p >= P - 64]
        t0 = time.time()
        lg = m.forward(toks[s:e], st, logits_positions=rel if rel else "none")
        if rel:
            samp.append(stats(lg, args.k))
            samp_pos.extend([s + r for r in rel])
        dt = time.time() - t0
        el = time.time() - t_start
        eta = el / e * (P - e)
        print(
            f"prefill [{s},{e}) {dt:.1f}s ({dt/(e-s)*1000:.0f} ms/tok)  total {el/60:.1f} min, "
            f"prefill ETA {eta/60:.1f} min",
            flush=True,
        )
        save({})
    if args.save_state:
        torch.save(st, os.path.join(args.out, d["name"] + "_state_after_prefill.pt"))
    # decode
    dec_stats, dec_logits, gen = [], [], []
    nxt = int(toks[P]) if toks.numel() > P else int(samp[-1]["argmax"][-1])
    for i in range(args.decode):
        gen.append(nxt)
        t0 = time.time()
        lg = m.decode(nxt, st)
        dec_stats.append(stats(lg, args.k))
        dec_logits.append(lg.clone())
        tf = toks.numel() > P + i + 1
        nxt = int(toks[P + i + 1]) if tf else int(lg[-1].argmax())
        if i % 10 == 0 or i == args.decode - 1:
            print(f"decode step {i} pos {P+i} {time.time()-t0:.2f}s", flush=True)
            save(
                dict(
                    decode=cat_stats(dec_stats),
                    decode_tokens=torch.tensor(gen),
                    decode_positions=torch.arange(P, P + len(gen)),
                )
            )
    save(
        dict(
            decode=cat_stats(dec_stats), decode_tokens=torch.tensor(gen), decode_positions=torch.arange(P, P + len(gen))
        )
    )
    torch.save(
        dict(logits=torch.cat(dec_logits, 0), tokens=torch.tensor(gen), positions=torch.arange(P, P + len(gen))),
        os.path.join(args.out, d["name"] + "_decode_logits_fp32.pt"),
    )
    print(f"done in {(time.time()-t_start)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["short", "long"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--prompt-len", type=int, default=32768)
    ap.add_argument("--decode", type=int, default=200)
    ap.add_argument("--sample-every", type=int, default=128)
    ap.add_argument("--save-state", action="store_true")
    a = ap.parse_args()
    if a.mode == "long" and a.chunk == 0:
        a.chunk = 2048
    (short if a.mode == "short" else long)(a)
