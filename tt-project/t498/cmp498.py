"""t498: compare old vs new encoder arms: prompt-embedding PCC per saved encode call, plus the timing lines."""
import glob
import os
import re
import sys

import torch

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


for f in sorted(glob.glob(f"{D}/out_old/emb_*.pt")):
    g = f.replace("out_old", "out_new")
    if not os.path.exists(g):
        continue
    o, n = torch.load(f), torch.load(g)
    for i, ((ov, oa), (nv, na)) in enumerate(zip(o["embeds"], n["embeds"])):
        line = f"{os.path.basename(f)}[{i}] prompt={o['prompts'][i][:40]!r} same_prompt={o['prompts'][i] == n['prompts'][i]}"
        line += f" video shape={tuple(ov.shape)} pcc={pcc(ov, nv):.6f} maxabs={float((ov - nv).abs().max()):.4g}"
        if oa is not None and na is not None:
            line += f" audio pcc={pcc(oa, na):.6f}"
        print(line)
for arm in ("old", "new"):
    log = f"{D}/out_{arm}/run.log"
    if os.path.exists(log):
        for l in open(log, errors="replace"):
            if re.search(r"STALE LTX-2.5|E2E_WALL_S|Total|Text enc|T498_EXIT|process wall|passed|failed", l):
                print(arm, l.rstrip()[:200])
