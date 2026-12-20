"""fp32 reference for the long-context copy check (serving/copy_ctx.py): the copy prompt of a given target length,
depth and seed (chat template, thinking off), teacher-forced on the marked passage + `<turn|>`, prefilled on CPU;
saves the next-token logits of every reply row in the replay golden format (goldens/replay/<name>, read by
tests/test_served_accuracy.py SA_REPLAY), so TT and fp32 can be compared at 100K+ positions, in particular the
probability of a stop token (<eos>, <turn|>, <|tool_response>) while the model copies.
Usage: python copy_ref.py <target_tokens> <out_prefix> [--depth 0.25] [--seed 0] [--threads 12]"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "serving"))
import copy_ctx
from make_goldens import render, tok
from ref_model import RefModel
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=int)
    ap.add_argument("out")
    ap.add_argument("--depth", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    prompt, passage = copy_ctx.build(a.target, a.depth, a.seed)
    a_ids = tok(render([{"role": "user", "content": prompt}], think=False), add_special_tokens=False).input_ids
    b_ids = tok(passage.strip(), add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<turn|>")]
    ids = a_ids + b_ids
    P, E = len(a_ids), len(ids)
    print(f"copy target {a.target}: prompt {P} reply {len(b_ids)}", flush=True)
    m = RefModel()
    cache = m.new_cache(trim_sliding=True)
    t0 = time.time()
    rows_wanted = torch.arange(P - 1, E - 1)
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
    save_file({"ids": torch.tensor(ids), "tail_logits": tail.contiguous()}, a.out + ".safetensors")
    json.dump(
        {
            "id": f"copy_{a.target}_d{a.depth}_s{a.seed}",
            "n_prompt": P,
            "n_head": P,
            "seconds": time.time() - t0,
            "role": [0] * P + [1] * len(b_ids),
            "note": "tail_logits[j]: next-token logits at absolute position P-1+j (teacher-forced on the passage)",
        },
        open(a.out + ".json", "w"),
    )
    print("saved", a.out, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
