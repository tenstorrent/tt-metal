"""t1138: a few Sulphur 3 weights (fetched by HTTP range request) beside base H3, ErosMax and the step adapters.

Usage: s3w.py S3HDR_DIR OUT.jsonl   (blocks 12 and 47, attn.to_q; about 77 MB fetched per weight)
"""
import json
import os
import sys
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wcheck as w  # noqa: E402

BLOCKS = (12, 47)


def remote_rows(h, key, rows):
    e = h["header"][key]
    assert e["dtype"] == "BF16", e
    per_row = 2 * e["shape"][1]
    a = 8 + h["header_bytes"] + e["data_offsets"][0] + rows[0] * per_row
    b = 8 + h["header_bytes"] + e["data_offsets"][0] + rows[1] * per_row
    req = urllib.request.Request(h["url"], headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "t1138"})
    with urllib.request.urlopen(req, timeout=600) as r:
        buf = bytearray(r.read())
    assert len(buf) == b - a, (len(buf), b - a)
    return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(rows[1] - rows[0], e["shape"][1]).float()


def stats(d):
    s = w.spectrum_stats(w.spectrum(d))
    return {k: s[k] for k in ("top1", "top128", "top256", "top512", "rank90", "rank99")}


def main():
    hdr_dir, out_path = sys.argv[1], sys.argv[2]
    torch.set_num_threads(4)
    files = {"s3": "s3.safetensors", "s3_raw": "s3_raw.safetensors"}
    hdrs = {k: json.load(open(os.path.join(hdr_dir, v + ".header.json"))) for k, v in files.items()}
    with open(out_path, "a") as out:
        for block in BLOCKS:
            key = f"blocks.{block}.attn.qkv_proj.weight"
            third = hdrs["s3"]["header"][key]["shape"][0] // 3
            target = f"transformer_blocks.{block}.attn.to_q"
            base = w.base_tensor(target + ".weight")
            s3 = remote_rows(hdrs["s3"], key, (0, third))
            raw = remote_rows(hdrs["s3_raw"], key, (0, third))
            n, t = w.comfy_weight(w.V1N, block, "attn.to_q"), w.comfy_weight(w.V1T, block, "attn.to_q")
            S, R, E, F = s3 - base, raw - base, n - base, t - base
            rec = {"target": target, "shape": list(base.shape),
                   "norm": {"base": w.fro(base), "S=s3-base": w.fro(S), "R=s3_raw-base": w.fro(R), "s3-s3_raw": w.fro(s3 - raw),
                            "E=erosmax_nonlow-base": w.fro(E), "F=erosmax_low-base": w.fro(F),
                            "erosmax_nonlow-s3": w.fro(n - s3), "erosmax_low-s3": w.fro(t - s3)},
                   "cos": {"S,E": w.cos(S, E), "S,F": w.cos(S, F), "S,R": w.cos(S, R), "S,low-nonlow": w.cos(S, t - n)},
                   "coef": {"S in E": w.cos(S, E) * w.fro(E) / w.fro(S), "S in F": w.cos(S, F) * w.fro(F) / w.fro(S)},
                   "spectrum": {"S": stats(S), "s3-s3_raw": stats(s3 - raw), "erosmax_low-s3": stats(t - s3),
                                "erosmax_nonlow-s3": stats(n - s3)},
                   "adapters": {}}
            for name in w.ADAPTERS:
                d = w.adapter_delta(name, target)
                if d is None:
                    continue
                delta = d[0]
                rec["adapters"][name] = {"norm": w.fro(delta), "cos(S,delta)": w.cos(S, delta), "cos(s3-s3_raw,delta)": w.cos(s3 - raw, delta),
                                         "cos(erosmax_low-s3,delta)": w.cos(t - s3, delta), "cos(F,delta)": w.cos(F, delta)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
        out.write(json.dumps({"done": True}) + "\n")


if __name__ == "__main__":
    main()
