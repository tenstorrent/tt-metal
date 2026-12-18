"""Host only (no device): run the CPU fp32 reference over a short chat prompt and save the MoE inputs of every MoE
block (u = shortcut_normed_in, router logits, top-k ids, latent) for precision emulations (tests/moe_lofi_emul.py).

python tests/moe_capture_u.py [--out /home/ttuser/bringup-nemochonk-claude/cache/moe_capture/u_capture.pt]
"""
import argparse
import os
import time

import torch

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.model import Capture, Reference
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.tok import encode_chat

PROMPT = [
    {"role": "system", "content": "You are a careful senior software engineer."},
    {"role": "user", "content": (
        "Here is a Python function that is supposed to merge overlapping intervals, but it returns wrong results "
        "for some inputs:\n\ndef merge(iv):\n    iv.sort()\n    out = [iv[0]]\n    for a, b in iv[1:]:\n"
        "        if a < out[-1][1]:\n            out[-1][1] = b\n        else:\n            out.append([a, b])\n"
        "    return out\n\nExplain the two bugs, give a corrected version with type hints, and describe its time "
        "complexity. Then, in one paragraph, explain why the sky appears blue during the day and red at sunset, "
        "and estimate how many piano tuners work in Chicago.")},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ttuser/bringup-nemochonk-claude/cache/moe_capture/u_capture.pt")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ids = encode_chat(PROMPT)
    print(f"prompt {len(ids)} tokens", flush=True)
    m = Reference()
    cap = Capture({"shortcut_normed_in", "router_logits", "topk_ids", "latent_in", "latent_out"})
    st = m.new_state()
    t0 = time.time()
    m.hidden(ids, st, cap, keep_weights=False)
    print(f"reference prefill {time.time() - t0:.0f} s", flush=True)
    torch.save({"ids": ids, "data": cap.data}, a.out)
    print("saved", a.out, len(cap.data), flush=True)


if __name__ == "__main__":
    main()
