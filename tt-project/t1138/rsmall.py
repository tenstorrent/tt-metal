"""t1138: which Sulphur 3 blocks does experimental/s3k8 keep, and is the time table the same?

Reads small tensors only, by HTTP range request, using the headers rhdr.py saved. Usage: rsmall.py HDR_DIR
"""
import json
import os
import struct
import sys
import urllib.request

import numpy as np

DT = {"BF16": 2, "F16": 2, "F32": 4}


def load(hdr_dir, name):
    with open(os.path.join(hdr_dir, name.replace("/", "__") + ".header.json")) as f:
        return json.load(f)


def tensor(h, key):
    e = h["header"][key]
    a, b = e["data_offsets"]
    base = 8 + h["header_bytes"]
    req = urllib.request.Request(h["url"], headers={"Range": f"bytes={base + a}-{base + b - 1}", "User-Agent": "t1138"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    assert len(raw) == b - a
    if e["dtype"] == "BF16":
        x = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        x = np.frombuffer(raw, dtype={"F16": "<f2", "F32": "<f4"}[e["dtype"]]).astype(np.float32)
    return x.reshape(e["shape"])


def main():
    hdr_dir = sys.argv[1]
    s3, k8 = load(hdr_dir, "s3.safetensors"), load(hdr_dir, "experimental/s3k8.safetensors")
    out = {}
    for key in ("adaln_t_table", "final_layer.video_out.weight"):
        a, b = tensor(s3, key), tensor(k8, key)
        out[key] = {"max_abs_diff": float(np.abs(a - b).max()), "norm_s3": float(np.linalg.norm(a))}
    for probe in ("norm1.weight", "attn.q_norm.weight"):
        full = [tensor(s3, f"blocks.{i}.{probe}") for i in range(50)]
        rows = []
        for j in range(42):
            x = tensor(k8, f"blocks.{j}.{probe}")
            d = [float(np.abs(x - f).max()) for f in full]
            i = int(np.argmin(d))
            rows.append((j, i, d[i], sorted(d)[1]))
        out[probe] = {"k8_block -> s3_block (max abs diff, runner-up)": rows,
                      "s3_blocks_not_matched": sorted(set(range(50)) - {r[1] for r in rows}),
                      "exact": sum(r[2] == 0.0 for r in rows)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
