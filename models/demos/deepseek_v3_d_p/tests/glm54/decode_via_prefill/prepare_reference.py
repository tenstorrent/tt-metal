# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the cache manifest and fetch just the two released gate projections via HTTP range requests."""

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import requests

j = Path(sys.argv[1])
orig = j / "reference"
orig.mkdir(exist_ok=True)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
REVISIONS = {
    "GLM-5.4": "cd20088dd857fdd2f08cf7a040e7d82a1133e32c",
    "GLM-5.4-BF16": "a546af7b525aac32187222e5fcff6a67ed960a08",
}
repo = "GLM-5.4-BF16" if "BF16" in os.environ["GLM54_HF_MODEL"] else "GLM-5.4"
hf = REVISIONS[repo]
cache = Path(os.environ["GLM54_STAGE_CACHE"])
ck = Path(os.environ["GLM54_HF_MODEL"])
files = json.loads((cache / "source.json").read_text())["files"]
for name in ["config.json", "model.safetensors.index.json"]:
    response = requests.get(f"https://huggingface.co/zai-org/{repo}/resolve/{hf}/{name}", timeout=45)
    response.raise_for_status()
    (orig / name).write_bytes(response.content)
    assert sha(orig / name) == sha(ck / name) == files[name][-1]
url = f"https://huggingface.co/api/models/zai-org/{repo}/revision/{hf}?blobs=true"
r = requests.get(url, timeout=25)
r.raise_for_status()
data = r.json()
assert data["sha"] == hf
oids = {f["rfilename"]: f["lfs"]["sha256"] for f in data["siblings"] if f["rfilename"].endswith(".safetensors")}
assert len(oids) == 282
assert set(oids) == {name for name in files if name.endswith(".safetensors")}
assert all(files[name][-1] == digest for name, digest in oids.items())
(j / "hf-manifest.json").write_text(
    json.dumps(
        dict(url=url, sha=hf, cache_manifest_sha256=sha(cache / "source.json"), matched_shards=len(oids), sha256=oids),
        indent=2,
    )
    + "\n"
)
print("HF shard hashes matched the cache source manifest", len(oids))

shard = json.loads((orig / "model.safetensors.index.json").read_text())["weight_map"]["loop_region_gate_1_0.weight"]
url = f"https://huggingface.co/zai-org/{repo}/resolve/{hf}/{shard}"


def read(a, b):
    with requests.get(url, headers={"Range": f"bytes={a}-{b-1}"}, stream=True, timeout=45) as r:
        print(r.status_code, r.headers.get("Content-Range"), flush=True)
        assert r.status_code == 206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b-1}/")
        raw = r.content
        assert len(raw) == b - a
        return raw


n = struct.unpack("<Q", read(0, 8))[0]
assert n < 2**22
offset = 8 + n
idx = json.loads(read(8, offset))
gates = {k: v for k, v in idx.items() if k.startswith("loop_region_gate_")}
print(gates, flush=True)
assert set(gates) == {f"loop_region_gate_1_{cycle}.{field}" for cycle in (0, 1) for field in ("weight", "bias")}
for k, v in gates.items():
    assert v["dtype"] == "BF16" and v["shape"] in [[1], [1, 6144]]
    a, b = v["data_offsets"]
    assert b - a in [2, 12288]
    data = read(a + offset, b + offset)
    print(k, hashlib.sha256(data).hexdigest())
    (orig / k).write_bytes(data)
