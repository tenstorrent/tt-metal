"""merge1123.py BASE.safetensors LORA.safetensors OUT_DIR NAME=STRENGTH [NAME=STRENGTH ...]   (CPU only)

Writes OUT_DIR/NAME.safetensors = BASE with the LoRA added at STRENGTH, and OUT_DIR/NAME.json, its record.
The add is task #1109's (tt-project/t1109/fuse1109.py, proven byte for byte against the served Mystic 0.25 file):
    W' = (W.float() + STRENGTH * (lora_B.float() @ lora_A.float())).to(W's own dtype)
for every LoRA target `diffusion_model.<stem>.lora_A/B.weight` whose `<stem>.weight` is in BASE with the shape
(B rows, A columns). The LoRA carries no alpha, so its scale is 1. A target that is not in BASE or has another shape is
skipped and named in the record, never guessed. Every other tensor is copied as the base's bytes, and the header is
the base's own, so the file has the base's size and layout. One tensor is in memory at a time.
Run through fasth3-cpu with python -I from another folder (the base and the LoRA are downloaded files).
"""
import hashlib
import json
import os
import struct
import sys
import time

import torch
from safetensors import safe_open

PRE, A, B = "diffusion_model.", ".lora_A.weight", ".lora_B.weight"
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
CHUNK = 1 << 26


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def raw(t):  # the tensor's bytes as the file holds them (little endian; bf16 has no numpy type of its own)
    t = t.contiguous()
    return (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()


def merge(base, lora_path, out, strength, base_sha, lora_sha):
    t0 = time.time()
    with open(base, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = f.read(n)
    header = json.loads(head)
    start = 8 + n
    entries = sorted(((k, v) for k, v in header.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0])
    rec = {"base": base, "base_sha256": base_sha, "lora": lora_path, "lora_sha256": lora_sha, "strength": strength,
           "tensors": len(entries), "merged": 0, "merged_by_dtype": {}, "skipped": [], "proof": {}}
    with safe_open(lora_path, framework="pt") as fl:
        keys = list(fl.keys())
        other = [k for k in keys if not (k.startswith(PRE) and (k.endswith(A) or k.endswith(B)))]
        stems = sorted({k[len(PRE):-len(A)] for k in keys if k.startswith(PRE) and k.endswith(A)})
        rec["lora_targets"], rec["lora_keys_of_another_form"] = len(stems), other
        want = {}
        for stem in stems:
            key = stem + ".weight"
            a, b = fl.get_slice(PRE + stem + A).get_shape(), fl.get_slice(PRE + stem + B).get_shape()
            if key not in header:
                rec["skipped"].append({"target": stem, "why": "not in the base file"})
            elif header[key]["shape"] != [b[0], a[1]] or header[key]["dtype"] not in DTYPES:
                rec["skipped"].append({"target": stem, "why": f"base {header[key]['dtype']} {header[key]['shape']}, LoRA B {b} A {a}"})
            else:
                want[key] = stem
        digest = hashlib.sha256()
        with open(base, "rb") as src, open(out + ".tmp", "wb") as dst:
            first = struct.pack("<Q", n) + head
            dst.write(first)
            digest.update(first)
            at = 0
            for key, e in entries:
                lo, hi = e["data_offsets"]
                assert lo == at, (key, lo, at)  # the base's tensors lie back to back
                at = hi
                src.seek(start + lo)
                if key in want:
                    stem = want[key]
                    w = torch.frombuffer(bytearray(src.read(hi - lo)), dtype=torch.int16 if e["dtype"] == "BF16" else DTYPES[e["dtype"]])
                    w = (w.view(torch.bfloat16) if e["dtype"] == "BF16" else w).reshape(e["shape"])
                    a, b = fl.get_tensor(PRE + stem + A).float(), fl.get_tensor(PRE + stem + B).float()
                    fused = (w.float() + strength * (b @ a)).to(w.dtype)
                    data = raw(fused)
                    assert len(data) == hi - lo, key
                    if len(rec["proof"]) < 3 or rec["merged"] == len(want) - 1:
                        rec["proof"][key] = {"before": hashlib.sha256(raw(w)).hexdigest()[:16], "after": hashlib.sha256(data).hexdigest()[:16],
                                             "moved_frac": round(float((fused != w).float().mean()), 6),
                                             "delta_rms": float((strength * (b @ a)).pow(2).mean().sqrt()), "weight_rms": float(w.float().pow(2).mean().sqrt())}
                    dst.write(data)
                    digest.update(data)
                    rec["merged"] += 1
                    rec["merged_by_dtype"][e["dtype"]] = rec["merged_by_dtype"].get(e["dtype"], 0) + 1
                    if rec["merged"] % 40 == 0:
                        print(f"[{time.time() - t0:6.1f}s] {rec['merged']}/{len(want)} merged", flush=True)
                else:
                    left = hi - lo
                    while left:
                        chunk = src.read(min(CHUNK, left))
                        assert chunk, key
                        dst.write(chunk)
                        digest.update(chunk)
                        left -= len(chunk)
            assert start + at == os.path.getsize(base), (start + at, os.path.getsize(base))
            dst.flush()
            os.fsync(dst.fileno())
    os.replace(out + ".tmp", out)
    rec.update(out=out, out_sha256=digest.hexdigest(), out_bytes=os.path.getsize(out), seconds=round(time.time() - t0, 1))
    assert rec["out_bytes"] == os.path.getsize(base)
    with safe_open(out, framework="pt") as fo, safe_open(base, framework="pt") as fb:  # read back through the library
        assert set(fo.keys()) == set(fb.keys())
        key = next(iter(want))
        rec["readback"] = {"target_differs": not torch.equal(fo.get_tensor(key), fb.get_tensor(key)),
                           "other_equal": torch.equal(fo.get_tensor("adaln_t_table"), fb.get_tensor("adaln_t_table")) if "adaln_t_table" in header else None}
    return rec


def main(base, lora_path, out_dir, *pairs):
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    os.makedirs(out_dir, exist_ok=True)
    base_sha, lora_sha = file_sha(base), file_sha(lora_path)
    print(f"MERGE1123 base {base_sha[:16]} lora {lora_sha[:16]}", flush=True)
    for pair in pairs:
        name, strength = pair.split("=")
        out = os.path.join(out_dir, name + ".safetensors")
        if os.path.exists(out) and os.path.exists(out[:-12] + ".json"):
            print(f"MERGE1123 {name}: already there", flush=True)
            continue
        rec = merge(base, lora_path, out, float(strength), base_sha, lora_sha)
        with open(out[:-12] + ".json.tmp", "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(out[:-12] + ".json.tmp", out[:-12] + ".json")
        print(f"MERGE1123 {name}: merged {rec['merged']} of {rec['lora_targets']} targets, skipped {len(rec['skipped'])}, "
              f"sha256 {rec['out_sha256']}, {rec['out_bytes']} bytes, {rec['seconds']} s", flush=True)
    print("MERGE1123 done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
