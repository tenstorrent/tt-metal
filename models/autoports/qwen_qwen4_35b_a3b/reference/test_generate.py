#!/usr/bin/env python3
"""(c) Generation sanity on the real checkpoint: greedy-decode N tokens from a short
chat prompt, thinking off (reasoning_effort="off") and on (default "high").
Prints the text and per-step timings; writes logs/generate_samples.txt."""
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Qwen4Ref, chat_ids, load_tokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def greedy(m, tok, ids, n, stop=(248046, 248044)):
    st = m.new_state()
    t0 = time.time()
    lg = m.forward(torch.tensor(ids), st, logits_positions="last")
    tp = time.time() - t0
    out = []
    td = []
    nxt = int(lg[-1].argmax())
    for _ in range(n):
        out.append(nxt)
        if nxt in stop:
            break
        t0 = time.time()
        lg = m.decode(nxt, st)
        td.append(time.time() - t0)
        nxt = int(lg[-1].argmax())
    return out, tp, td


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    tok = load_tokenizer()
    m = Qwen4Ref()
    msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
    lines = []
    for label, kw in [("thinking off", dict(reasoning_effort="off")), ("thinking on", {})]:
        ids = chat_ids(tok, msgs, **kw)
        out, tp, td = greedy(m, tok, ids, n)
        txt = tok.decode(out)
        s = (
            f"=== {label}: prompt {len(ids)} tok, prefill {tp:.1f}s ({tp/len(ids)*1000:.0f} ms/tok), "
            f"decode {len(td)} steps mean {sum(td)/max(len(td),1):.2f}s/step\n{txt!r}\n"
        )
        print(s, flush=True)
        lines.append(s)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    lines.append(f"peak RSS {rss:.1f} GB\n")
    print(lines[-1])
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    open(os.path.join(HERE, "logs", "generate_samples.txt"), "w").writelines(lines)


if __name__ == "__main__":
    main()
