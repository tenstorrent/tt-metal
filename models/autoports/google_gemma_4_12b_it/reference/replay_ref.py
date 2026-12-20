"""fp32 reference for an eval reply (teacher-forced): rebuilds the served token ids of a GPQA reply (chat template,
thinking on, then `<|channel>thought\n` + reasoning + `<channel|>` + content), prefills them on CPU and saves the
next-token logits of a W-row window in the long32k golden format, for tests/test_served_accuracy.py (SA_REPLAY).
Window: --at loop  -> starts 128 tokens before the first 8-token repetition run (loop onset)
        --at end   -> the last W rows of the reply
        --at <int> -> starts at that token position
Usage: python replay_ref.py <replies.jsonl> <id> <out_prefix> [--at end|loop|N] [--w 256] [--eval gpqa198|bbeh|mmmlu] [--seed 2026]
Saves ids (only up to the window end), tail_logits [W, V] (row j = position P-1+j), json n_prompt = P, role."""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evals"))
from make_goldens import render, tok
from ref_model import RefModel
from safetensors.torch import save_file


def loop_onset(ids, n=8, reps=6):
    """First position where an n-token block repeats `reps` times back to back (period <= n)."""
    for p in range(len(ids) - n * reps):
        for per in range(1, n + 1):
            blk = ids[p : p + per]
            if all(ids[p + k * per : p + (k + 1) * per] == blk for k in range(1, reps * n // per)):
                return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replies")
    ap.add_argument("id")
    ap.add_argument("out")
    ap.add_argument("--at", default="end")
    ap.add_argument("--w", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--eval", default="gpqa198", choices=["gpqa198", "bbeh", "mmmlu"])
    ap.add_argument("--seed", type=int, default=2026)  # mmmlu task-list seed
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rows = [json.loads(l) for l in open(a.replies)]
    r = next(x for x in rows if x["id"] == a.id)
    if a.eval == "mmmlu":
        import mmmlu as Mm

        qs = {q["id"]: q for q in Mm.load(50, a.seed)[0]}
    elif a.eval == "bbeh":
        import bbeh as B

        qs = {q["id"]: q for q in B.load("mini", None, 0)[0]}
    else:
        import gpqa as G

        qs = {q["id"]: q for q in G.load("gpqa198")}
    q = qs[a.id]
    head = render([{"role": "user", "content": q["prompt"]}], think=True)
    gen = "<|channel>thought\n" + (r.get("reasoning") or "") + "<channel|>" + (r.get("content") or "")
    a_ids = tok(head, add_special_tokens=False).input_ids
    b_ids = tok(gen, add_special_tokens=False).input_ids
    ids = a_ids + b_ids
    if a.at == "end":
        P = len(ids) - a.w + 1
    elif a.at == "loop":
        o = loop_onset(b_ids)
        assert o is not None, "no loop found"
        P = len(a_ids) + max(1, o - 128)
    else:
        P = int(a.at)
    P = max(len(a_ids), P)
    E = min(len(ids), P + a.w - 1)  # ids up to the window end
    ids = ids[:E]
    W = E - P + 1
    print(f"{a.id}: prompt {len(a_ids)} reply {len(b_ids)} window [{P-1},{E-1}) W={W}", flush=True)
    m = RefModel()
    cache = m.new_cache(trim_sliding=True)
    t0 = time.time()
    rows_wanted = torch.arange(P - 1, E - 1)  # each predicts the next token
    out = []
    with torch.no_grad():
        for c0 in range(0, E - 1, a.chunk):
            x = torch.tensor(ids[c0 : min(E - 1, c0 + a.chunk)])
            sel = rows_wanted[(rows_wanted >= c0) & (rows_wanted < c0 + len(x))] - c0
            lg, cache = m.forward(x, cache, c0, head_rows=sel)
            if len(sel):
                out.append(lg.clone())
            print("prefill", c0 + len(x), "%.0fs" % (time.time() - t0), flush=True)
    tail = torch.cat(out)
    assert tail.shape[0] == W - 1, (tail.shape, W)
    save_file({"ids": torch.tensor(ids), "tail_logits": tail.contiguous()}, a.out + ".safetensors")
    json.dump(
        {
            "id": a.id,
            "n_prompt": P,
            "n_head": len(a_ids),
            "at": a.at,
            "seconds": time.time() - t0,
            "role": [0] * len(a_ids) + [1] * (len(ids) - len(a_ids)),
            "pred": r.get("pred"),
            "gold": r.get("gold"),
            "note": "tail_logits[j]: next-token logits at absolute position P-1+j (teacher-forced on the served reply)",
        },
        open(a.out + ".json", "w"),
    )
    print("saved", a.out, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
