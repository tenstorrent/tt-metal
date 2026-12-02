"""t1108: do the tensors Turbo and Mystic 0.25 share come out of the re-pack identical?

Task #1111 read the two served files: Mystic 0.25 (v1tm025.safetensors) is Turbo (v1t.safetensors) with the Mystic LoRA
fused in on 202 tensors; the other 332 tensors are Turbo's bit for bit. Both files reach tt-metal main through the same
driver-side re-pack (repack1108.repack, the call the device driver makes). This check runs that call on each file on
the CPU, hashes every tensor it returns, and says which re-packed tensors are identical between the two and whether
every one made only from shared file tensors is. Nothing is kept but the json line.

  python -I same1108.py <out.json>     (through fasth3-cpu; about 66 GB of memory, one file at a time)
"""
import hashlib
import json
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import repack1108 as rp  # noqa: E402

FILES = {"v1t": "/home/sulphur/models/v1/v1t.safetensors", "m025": "/home/sulphur/models/v1/v1tm025.safetensors"}


def sha(t):
    t = t.contiguous()
    return hashlib.sha256(memoryview(t.view(torch.uint8).numpy())).hexdigest() + f":{t.dtype}:{list(t.shape)}"


def repacked(path):
    state, info = rp.repack(log=lambda m: print(m, flush=True), path=path)
    out = {k: sha(v) for k, v in state.items()}
    del state
    return out, {k: v for k, v in info.items() if k != "casts"}


def source(path):
    """Per file tensor: its hash and the re-packed names made from it."""
    hashes, made = {}, {}
    with safe_open(path, framework="pt", device="cpu") as h:
        for key in h.keys():
            t = h.get_tensor(key)
            hashes[key] = sha(t)
            if key in rp._DROPPED:
                made[key] = []  # the AdaLN table, basis and mean: they go into every unfolded AdaLN linear
            elif key.endswith("adaln_proj.linear.bias") or rp.is_adaln_weight(key):
                made[key] = [rp.rename(key[: -len("bias")] + "weight" if key.endswith("bias") else key), rp.rename(key[: -len("weight")] + "bias" if key.endswith("weight") else key)]
            else:
                made[key] = [name for name, _ in rp.convert(key, t)]
    return hashes, made


def main(dst):
    torch.set_num_threads(4)
    out, info, src, made = {}, {}, {}, {}
    for label, path in FILES.items():
        out[label], info[label] = repacked(path)
        src[label], made[label] = source(path)
        print(f"[same] {label}: {len(out[label])} re-packed tensors, {len(src[label])} file tensors", flush=True)
    a, b = out["v1t"], out["m025"]
    assert set(a) == set(b) and set(src["v1t"]) == set(src["m025"])
    shared_src = sorted(k for k in src["v1t"] if src["v1t"][k] == src["m025"][k])
    fused_src = sorted(k for k in src["v1t"] if src["v1t"][k] != src["m025"][k])
    adaln_shared = all(k in shared_src for k in rp._DROPPED if k in src["v1t"])
    # a re-packed tensor is 'from shared tensors only' when no fused file tensor goes into it (the time embedder comes
    # from base H3 for both; an unfolded AdaLN linear also needs the table, basis and mean shared)
    touched = {name for k in fused_src for name in made["v1t"][k]}
    if not adaln_shared:
        touched |= {name for k in src["v1t"] if (k.endswith("adaln_proj.linear.bias") or rp.is_adaln_weight(k)) for name in made["v1t"][k]}
    from_shared = sorted(set(a) - touched)
    same = sorted(k for k in a if a[k] == b[k])
    differ = sorted(k for k in a if a[k] != b[k])
    bad = sorted(k for k in from_shared if a[k] != b[k])
    row = {
        "file_tensors": len(src["v1t"]),
        "file_tensors_shared": len(shared_src),
        "file_tensors_fused": len(fused_src),
        "adaln_table_basis_mean_shared": adaln_shared,
        "repacked_tensors": len(a),
        "repacked_identical": len(same),
        "repacked_differ": len(differ),
        "repacked_from_shared_only": len(from_shared),
        "repacked_from_shared_only_that_differ": len(bad),
        "differ_not_from_fused": bad[:10],
        "fused_file_tensors_sample": fused_src[:6],
        "repacked_differ_sample": differ[:6],
        "info": info,
        "verdict": "shared tensors come out identical for both files" if not bad else "MISMATCH on shared tensors",
    }
    with open(dst, "w") as f:
        f.write(json.dumps(row) + "\n")
    print("SAME_DONE", json.dumps({k: v for k, v in row.items() if k != "info"}), flush=True)
    return 0 if not bad else 5


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
