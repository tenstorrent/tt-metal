#!/usr/bin/env python3
"""dry1112_cand.py DRIVER TURBO LORA STRENGTH PROOF.json: the device driver's own fuse function on the host CPU.

Takes fuse_state (and what it needs) out of drive_t1112_cand.py's source, without importing the driver (it loads
ttnn), runs it on a dict that holds the proof's picks as read from the Turbo file, and compares the sha256 of
the fused tensors with fuseproof1112.py's record (fuse_det.py's arithmetic, written apart). The torch thread count
is left at the caller's on purpose: fuse_state sets one thread itself. Read only; prints DRY1112 lines.
Run with `python -I` through tt-project/harness/bin/fasth3-cpu (fuseproof1112.sh dry)."""
import ast
import hashlib
import json
import os
import sys
import time

import torch
from safetensors import safe_open


def stages(turbo, lora, strength, key):
    pre, stem = "diffusion_model.", key[: -len(".weight")]
    with safe_open(turbo, framework="pt") as f:
        t = f.get_tensor(key)
    with safe_open(lora, framework="pt") as f:
        a, b = f.get_tensor(pre + stem + ".lora_A.weight"), f.get_tensor(pre + stem + ".lora_B.weight")
    outer = torch.get_num_threads()
    out = {"key": key, "shape": list(t.shape), "threads_outside": outer}
    for n in (1, outer):
        torch.set_num_threads(n)
        r, t0 = {}, time.perf_counter()

        def lap(name, v):
            nonlocal t0
            r[name] = round(time.perf_counter() - t0, 3)
            t0 = time.perf_counter()
            return v
        tf = lap("float", t.float())
        d = lap("matmul", b.float() @ a.float())
        sd = lap("scale", strength * d)
        w32 = lap("add", tf + sd)
        w = lap("cast", w32.to(t.dtype))
        lap("equal", torch.equal(w, t))
        out[f"threads_{n}"] = r
    torch.set_num_threads(outer)
    t0 = time.perf_counter()
    for _ in range(4):
        torch.set_num_threads(1)
        torch.set_num_threads(outer)
    out["thread_switch_x4_s"] = round(time.perf_counter() - t0, 3)
    print("DRY1112 stages " + json.dumps(out))
    return 0


def main(driver, turbo, lora, strength, proof_file):
    tree = ast.parse(open(driver).read())
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in ("fuse_state", "_sha_bytes"))
            or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple)
                and [e.id for e in n.targets[0].elts] == ["PRE", "LA", "LB"])]
    assert len(keep) == 3, [type(n).__name__ for n in keep]
    ns = {"torch": torch, "safe_open": safe_open, "hashlib": hashlib}
    exec(compile(ast.Module(body=keep, type_ignores=[]), driver, "exec"), ns)
    proof = json.load(open(proof_file))
    assert (proof["turbo"], proof["lora"], proof["strength"]) == (turbo, lora, float(strength))
    if os.environ.get("DRY1112_TIME"):  # where one big target's fuse time goes, per stage and thread count
        return stages(turbo, lora, float(strength), proof["picks"][1])
    with safe_open(turbo, framework="pt") as f:
        state = {k: f.get_tensor(k) for k in proof["picks"]}
    before = {k: ns["_sha_bytes"](t) for k, t in state.items()}
    threads, t0 = torch.get_num_threads(), time.perf_counter()
    fused, changed = ns["fuse_state"](state, lora, float(strength), partial=True)
    fuse_s = round(time.perf_counter() - t0, 2)
    got = {k: ns["_sha_bytes"](state[k]) for k in proof["picks"]}
    want = {k: proof["fused"][k]["sha256"] for k in proof["picks"]}
    ok = (got == want and fused == len(proof["picks"]) and torch.get_num_threads() == threads
          and all(before[k] == proof["fused"][k]["before_sha256"] for k in before))
    print("DRY1112 " + json.dumps({"match": got == want, "fused": fused, "changed": changed, "threads_outside": threads, "fuse_s": fuse_s,
                                   "got": {k: v[:16] for k, v in got.items()}, "want": {k: v[:16] for k, v in want.items()}}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:6]))
