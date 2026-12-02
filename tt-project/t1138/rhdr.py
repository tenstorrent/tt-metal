"""t1138: read a safetensors header from a public Hugging Face file by HTTP range requests (no token, no download).

Usage: rhdr.py OUT_DIR REPO FILE [FILE...]   writes OUT_DIR/<file with / as __>.header.json and prints a summary.
The first 8 bytes give the header length (little-endian u64); the header is JSON.
"""
import collections
import json
import os
import re
import struct
import sys
import urllib.request


def fetch(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "t1138-header-reader"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read(), r.headers.get("Content-Range"), r.headers.get("X-Linked-Etag") or r.headers.get("ETag")


def main():
    out_dir, repo, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out_dir, exist_ok=True)
    for name in files:
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        head, content_range, etag = fetch(url, 0, 7)
        (n,) = struct.unpack("<Q", head)
        if n > 64 << 20:
            print(name, "header length", n, "refused")
            continue
        raw, _, _ = fetch(url, 8, 8 + n - 1)
        hdr = json.loads(raw)
        path = os.path.join(out_dir, name.replace("/", "__") + ".header.json")
        with open(path, "w") as f:
            json.dump({"url": url, "content_range": content_range, "etag": etag, "header_bytes": n, "header": hdr}, f)
        meta = hdr.pop("__metadata__", {})
        dtypes = collections.Counter(v["dtype"] for v in hdr.values())
        groups = collections.Counter(re.sub(r"\.\d+\.", ".N.", k) for k in hdr)
        print(f"== {name}: total {content_range}, header {n} bytes, {len(hdr)} tensors, dtypes {dict(dtypes)}")
        print("   metadata:", {k: (v if len(str(v)) < 300 else str(v)[:300] + "...") for k, v in meta.items()})
        for g, c in sorted(groups.items()):
            first = next(k for k in hdr if re.sub(r"\.\d+\.", ".N.", k) == g)
            print(f"   {c:4d} x {g} {hdr[first]['shape']} {hdr[first]['dtype']}")


if __name__ == "__main__":
    main()
