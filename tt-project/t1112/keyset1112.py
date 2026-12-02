"""keyset1112.py <turbo file> <mystic file> <out.json>: which tensors differ between the two served files (task #1112).

Reads both files only as tensors (safetensors), one key at a time. Writes the differing keys, whether they are exactly
the 202 the task names (100 attention, 100 MLP, 2 audio), and the sha256 of each differing tensor in both files (the
bytes as the loader gets them: `sha`), for the job log's proof of an arm. Run with `python -I` through fasth3-cpu.
"""
import hashlib
import json
import os
import sys

import torch
from safetensors import safe_open

ATTN = [f"blocks.{n}.attn.{k}.weight" for n in range(50) for k in ("qkv_proj", "out_proj")]
MLP = [f"blocks.{n}.mlp.{k}.weight" for n in range(50) for k in ("fc1", "fc2")]
AUDIO = ["audio_patch_proj.weight", "final_layer.audio_out.weight"]


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(turbo: str, mystic: str, out: str) -> int:
    rows, differ, only = {}, [], {"turbo": [], "mystic": []}
    with safe_open(turbo, framework="pt") as a, safe_open(mystic, framework="pt") as b:
        ka, kb = set(a.keys()), set(b.keys())
        only["turbo"], only["mystic"] = sorted(ka - kb), sorted(kb - ka)
        for i, key in enumerate(sorted(ka & kb)):
            x, y = a.get_tensor(key), b.get_tensor(key)
            same = x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
            if not same:
                differ.append(key)
                rows[key] = {"dtype": [str(x.dtype), str(y.dtype)], "shape": [list(x.shape), list(y.shape)],
                             "turbo": sha(x), "mystic": sha(y)}
            if i % 50 == 0:
                print(f"KEYSET1112 {i} of {len(ka & kb)} read, {len(differ)} differ", flush=True)
    want = set(ATTN + MLP + AUDIO)
    got = set(differ)
    res = {
        "turbo": turbo, "mystic": mystic, "keys": [len(ka), len(kb)], "only_in": only, "differ": len(differ),
        "attn_differ": len(got & set(ATTN)), "mlp_differ": len(got & set(MLP)), "audio_differ": sorted(got & set(AUDIO)),
        "named_but_same": sorted(want - got), "differ_but_not_named": sorted(got - want),
        "exact": got == want and not only["turbo"] and not only["mystic"], "sha": rows,
    }
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    print("KEYSET1112", json.dumps({k: v for k, v in res.items() if k != "sha"}), flush=True)
    return 0 if res["exact"] else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
