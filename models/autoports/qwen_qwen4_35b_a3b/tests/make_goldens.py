#!/usr/bin/env python3
"""fp32 CPU goldens for the prefill tests (no device: runs outside the job queue).

    python make_goldens.py short   # ~200-token chat-formatted reasoning prompt, one-shot, full per-layer dump
    python make_goldens.py long --len 2304   # longer prompt (sparse QSA positions >= 2051), QSA/indexer dumps only

Writes <cache>/goldens/<name>.pt with tokens, per-layer tensors (bf16 to save space, logits fp32), router
choices, and the full reference state after the prompt.
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
from qwen4_ref import GDNState, QSAState, Qwen4Ref, chat_ids, load_tokenizer  # noqa: E402

OUT = os.environ.get("QWEN4_GOLDEN_DIR", "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens")

SHORT_MSG = (
    "A train leaves city A at 9:00 traveling toward city B at 80 km/h. Another train leaves city B at 10:00 "
    "traveling toward city A at 100 km/h. The cities are 530 km apart. At what time do the trains meet, and how "
    "far from city A are they at that moment? Think step by step, check your arithmetic, and then explain in two "
    "sentences why the answer would change if the second train left at 9:30 instead. Finally, state one general "
    "principle about relative speed that this problem illustrates, and give a second short example of it."
)


def long_text(tok, n):
    """Deterministic long natural-ish text: the repo's own README/docs concatenated, tokenized to n tokens."""
    root = os.path.join(HERE, "..", "..", "..", "..")
    srcs = []
    for p in ["README.md", "CONTRIBUTING.md", "tech_reports/LLMs/llms.md", "METALIUM_GUIDE.md"]:
        fp = os.path.join(root, p)
        if os.path.exists(fp):
            srcs.append(open(fp, errors="ignore").read())
    text = "\n\n".join(srcs)
    msgs = [{"role": "user", "content": "Summarize the key ideas of the following document.\n\n" + text}]
    ids = chat_ids(tok, msgs)
    assert len(ids) >= n, (len(ids), n)
    return ids[:n]


def state_to_dict(st):
    d = {"pos": st.pos}
    for li, s in enumerate(st.layers):
        if isinstance(s, GDNState):
            d[f"L{li}.gdn_conv"] = s.conv.clone()
            d[f"L{li}.gdn_rec"] = s.rec.clone()
        else:
            d[f"L{li}.qsa_k"] = s.k.clone()
            d[f"L{li}.qsa_v"] = s.v.clone()
            d[f"L{li}.idx_raw"] = s.idx_raw.clone()
            d[f"L{li}.idx_comp"] = s.idx_comp.clone()
    for li, p in st.ple.items():
        d[f"L{li}.ple_conv"] = p.conv.clone()
        d[f"L{li}.ple_ctx"] = p.ctx.clone()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["short", "long"])
    ap.add_argument("--len", type=int, default=2304)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok = load_tokenizer()
    m = Qwen4Ref(threads=a.threads)
    if a.mode == "short":
        ids = chat_ids(tok, [{"role": "user", "content": SHORT_MSG}])
        name = "short"
    else:
        ids = long_text(tok, a.len)
        name = f"long{a.len}"
    T = len(ids)
    print(f"{name}: {T} tokens", flush=True)
    st = m.new_state()
    dump = {}
    t0 = time.time()
    logits = m.forward(torch.tensor(ids), st, dump=dump, logits_positions="all" if a.mode == "short" else "last")
    print(f"forward {time.time() - t0:.1f}s", flush=True)
    keep = {}
    for k, v in dump.items():
        if a.mode == "long" and not any(s in k for s in ("qsa", "attn_in", "attn_out", "final")):
            continue
        if isinstance(v, torch.Tensor):
            keep[k] = v.to(torch.bfloat16) if a.mode == "long" and v.is_floating_point() and v.dim() >= 2 else v
        else:
            keep[k] = v
    out = {"tokens": torch.tensor(ids), "dump": keep, "state": state_to_dict(st), "logits": logits.float()}
    torch.save(out, os.path.join(OUT, f"{name}.pt"))
    print("saved", os.path.join(OUT, f"{name}.pt"), flush=True)


if __name__ == "__main__":
    main()
