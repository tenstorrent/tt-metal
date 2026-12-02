#!/usr/bin/env python3
"""fuse1109.py OUT.json: is a plain LoRA add the fuse that made the served Mystic 0.25 file? (host CPU, read only)

  W(s) = W_turbo + s * (B @ A)          fp32, then rounded to the file's bf16
for every one of the LoRA's targets (MysticXXX_MMH3-V5.safetensors: `diffusion_model.<key>.lora_A/B.weight`, no
alpha keys, so the file's own scale is 1), against /home/sulphur/models/v1/v1tm025.safetensors at s = 0.25. Every
tensor the LoRA does not target is compared byte for byte between the Turbo file and the 0.25 file.
drive_t1109.py applies the same add at 0.05, 0.10 and 0.15 when it loads the Turbo file.
Run with `python -I` through tt-project/harness/bin/fasth3-cpu."""
import hashlib
import json
import sys
import time

import torch
from safetensors import safe_open

TURBO = "/home/sulphur/models/v1/v1t.safetensors"
M025 = "/home/sulphur/models/v1/v1tm025.safetensors"
LORA = "/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors"
PRE, A, B = "diffusion_model.", ".lora_A.weight", ".lora_B.weight"


def targets(lora):
    keys = list(lora.keys())
    assert all(k.startswith(PRE) and k.endswith((A, B)) for k in keys), [k for k in keys if not k.endswith((A, B))][:5]
    stems = sorted({k[len(PRE): -len(A)] for k in keys})
    assert len(keys) == 2 * len(stems), (len(keys), len(stems))
    return stems


PICKS = ("blocks.0.mlp.fc2.weight", "blocks.25.mlp.fc2.weight", "blocks.49.mlp.fc2.weight")


def sha(t):
    """sha256 (16 hex) of a tensor's own bytes: a bf16 tensor is hashed as its 16-bit words."""
    t = t.detach().contiguous()
    t = t.view(torch.int16) if t.dtype == torch.bfloat16 else t
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]


def fuse_state(state, lora_path, strength, partial=False):
    """Add strength x (B @ A) to every LoRA target of a raw Comfy state dict (the Turbo file as read), in fp32,
    rounded to bf16: the expression main() proves against the served 0.25 file. Returns the proof record: the
    sha of three targets before and after. partial: a test dict that holds only some targets."""
    from safetensors.torch import load_file

    t0 = time.time()
    lora = load_file(str(lora_path))
    stems = targets(lora)
    assert partial or len(stems) == 202, len(stems)
    info = {"lora": str(lora_path), "strength": strength, "targets": 0, "before": {}, "after": {}}
    for stem in stems:
        key = stem + ".weight"
        if partial and key not in state:
            continue
        a, b = lora[PRE + stem + A].float(), lora[PRE + stem + B].float()
        w = state[key]
        assert w.dtype == torch.bfloat16 and tuple(w.shape) == (b.shape[0], a.shape[1]), (key, w.dtype, w.shape, a.shape, b.shape)
        if key in PICKS:
            info["before"][key] = sha(w)
        state[key] = (w.float() + strength * (b @ a)).to(torch.bfloat16)
        if key in PICKS:
            info["after"][key] = sha(state[key])
        info["targets"] += 1
    assert partial or (info["targets"] == 202 and len(info["after"]) == len(PICKS)), info
    info["fuse_s"] = round(time.time() - t0, 1)
    return info


def install(comfy_h3, cache, strength, lora_path, record, log=print, write_cache=False):
    """drive_t1109.py's load hooks (check1109.py's dry mode runs the same ones on the CPU). The pipeline reads
    the Turbo file and calls comfy_h3.convert_comfy_state_dict on it: the hook fuses the LoRA into the raw dict
    first. cache.load_model for the transformer is told not to write a cache (a cache folder with no transformer
    leaf is a miss, so the fused dict is what the device gets), and the dict its reader hands over is hashed on
    the three proof tensors and compared with the fuse's own record. Returns the function that removes the hooks."""
    convert0, load0 = comfy_h3.convert_comfy_state_dict, cache.load_model

    def convert(state, *args, **kw):
        info = fuse_state(state, lora_path, strength)
        record.setdefault("fuses", []).append(info)
        log("T1109 fuse " + json.dumps(info))
        return convert0(state, *args, **kw)

    def load(tt_model, **kw):
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith(("comfy_", "transformer")) or get0 is None:
            return load0(tt_model, **kw)

        def get():
            t0 = time.time()
            state = get0()
            handed = {k: sha(state[comfy_h3.comfy_key_to_diffusers(k)]) for k in PICKS}
            record.update(handed=handed, subfolder=sub, read_s=round(time.time() - t0, 1), cache_written=bool(write_cache))
            log("T1109 handed to the loader " + json.dumps(record["handed"]) + f" subfolder {sub} read+fuse+convert {record['read_s']} s")
            assert record.get("fuses") and handed == record["fuses"][-1]["after"], (handed, record.get("fuses"))
            return state

        kw["get_torch_state_dict"], kw["create_cache"] = get, bool(write_cache)
        t0 = time.time()
        out = load0(tt_model, **kw)
        record["transformer_load_s"] = round(time.time() - t0, 1)
        return out

    comfy_h3.convert_comfy_state_dict, cache.load_model = convert, load

    def remove():
        comfy_h3.convert_comfy_state_dict, cache.load_model = convert0, load0

    return remove


def main(out):
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    t0 = time.time()
    rec = {"turbo": TURBO, "mystic_025": M025, "lora": LORA, "strength": 0.25, "targets": [], "others": {}}
    with safe_open(TURBO, framework="pt") as ft, safe_open(M025, framework="pt") as fm, safe_open(LORA, framework="pt") as fl:
        kt, km = set(ft.keys()), set(fm.keys())
        rec["keys"] = {"turbo": len(kt), "mystic_025": len(km), "only_turbo": sorted(kt - km), "only_mystic": sorted(km - kt)}
        stems = targets(fl)
        hit = set()
        for i, stem in enumerate(stems):
            key = stem + ".weight"
            assert key in kt and key in km, key
            hit.add(key)
            a, b = fl.get_tensor(PRE + stem + A).float(), fl.get_tensor(PRE + stem + B).float()
            wt, wm = ft.get_tensor(key), fm.get_tensor(key)
            assert wt.dtype == wm.dtype == torch.bfloat16 and wt.shape == wm.shape == (b.shape[0], a.shape[1]), (key, wt.shape, a.shape, b.shape)
            delta = b @ a
            mine = (wt.float() + 0.25 * delta).to(torch.bfloat16)
            same = float((mine == wm).float().mean())
            err = (mine.float() - wm.float()).abs()
            moved = (wm.float() - wt.float())
            want = 0.25 * delta
            rec["targets"].append({
                "key": key, "shape": list(wt.shape), "rank": int(a.shape[0]), "equal_frac": round(same, 6),
                "max_abs_err": float(err.max()), "delta_abs_max": float(want.abs().max()), "delta_rms": float(want.pow(2).mean().sqrt()),
                # the file's own change against the plain add: 1.0 and a small residue when the fuse was this add
                "slope": float((moved * want).sum() / want.pow(2).sum()),
                "residue_rms": float((moved - want).pow(2).mean().sqrt()),
                "weight_rms": float(wt.float().pow(2).mean().sqrt()),
            })
            if i % 20 == 0:
                print(f"[{time.time() - t0:6.1f}s] {i + 1}/{len(stems)} {key} equal {same:.6f} max err {float(err.max()):.3g}", flush=True)
        same_bytes, differ = 0, []
        for key in sorted((kt & km) - hit):
            x, y = ft.get_tensor(key), fm.get_tensor(key)
            if x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y):
                same_bytes += 1
            else:
                differ.append({"key": key, "shape": [list(x.shape), list(y.shape)], "dtype": [str(x.dtype), str(y.dtype)],
                               "max_abs": float((x.float() - y.float()).abs().max()) if x.shape == y.shape else None})
        rec["others"] = {"count": len((kt & km) - hit), "same_bytes": same_bytes, "differ": differ}
        rec["lora_sha256_first_MiB"] = hashlib.sha256(open(LORA, "rb").read(1 << 20)).hexdigest()[:16]
    t = rec["targets"]
    rec["summary"] = {
        "targets": len(t), "all_bytes_equal": sum(1 for x in t if x["equal_frac"] == 1.0),
        "min_equal_frac": min(x["equal_frac"] for x in t), "max_abs_err": max(x["max_abs_err"] for x in t),
        "slope_min": min(x["slope"] for x in t), "slope_max": max(x["slope"] for x in t),
        "others_same_bytes": same_bytes, "others_differ": len(differ), "seconds": round(time.time() - t0, 1),
    }
    json.dump(rec, open(out + ".tmp", "w"), indent=1)
    import os
    os.replace(out + ".tmp", out)
    print("FUSE1109 " + json.dumps(rec["summary"]), flush=True)
    print("others that differ:", json.dumps(differ)[:1500], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
