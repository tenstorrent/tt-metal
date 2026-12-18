"""CPU-only fp32 reference for a self-made text longer than the sliding window (no device): per-layer in/out and the
softcapped logits of every position. Layer-streamed (8 layers resident at a time).
Usage: python tests/make_selfref.py N  -> /home/ttuser/bringup-gemma4-12b-p300/logs/prefill/selfref_N.safetensors"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
from ref_model import RefModel  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

OUT = "/home/ttuser/bringup-gemma4-12b-p300/logs/prefill"


def text_ids(n):
    from ref_model import SNAP
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SNAP)
    src = open(os.path.join(MODEL, "reference", "make_goldens.py")).read()
    src += open(os.path.join(MODEL, "serving", "PLUGIN_CONTRACT.md")).read()
    ids = tok(src, add_special_tokens=True).input_ids
    assert len(ids) >= n, len(ids)
    return torch.tensor(ids[:n])


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("NT", "8")))
    n = int(sys.argv[1])
    ids = text_ids(n)
    T = {"ids": ids}
    t0 = time.time()
    with torch.no_grad():
        m = RefModel(layers=[])
        h = m.embed(ids)
        cache = m.new_cache()
        for g in range(0, 48, 8):
            m2 = RefModel(layers=list(range(g, g + 8)))
            for i in range(g, g + 8):
                T[f"layer{i}.in"] = h.clone()
                h = m2.layer(i, h, cache, 0)
                T[f"layer{i}.out"] = h.clone()
                cache["K"][i] = cache["V"][i] = None
            del m2
            print("layers", g + 8, time.time() - t0, flush=True)
        T["logits"] = torch.cat([m.head(h[j : j + 256]) for j in range(0, n, 256)]).contiguous()
    os.makedirs(OUT, exist_ok=True)
    save_file(T, f"{OUT}/selfref_{n}.safetensors")
    print("done", time.time() - t0, flush=True)
