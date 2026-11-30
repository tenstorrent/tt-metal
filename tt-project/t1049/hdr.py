# t1049: read safetensors headers only (no tensor data): metadata, dtype counts, header hash; for a LoRA: rank and layers.
# usage: python -I hdr.py FILE [--lora]
import collections, hashlib, json, re, struct, sys

p = sys.argv[1]
with open(p, "rb") as f:
    raw = f.read(8)
    n = struct.unpack("<Q", raw)[0]
    hb = f.read(n)
h = json.loads(hb)
meta = h.pop("__metadata__", None)
print("file", p)
print("header_bytes", n, "header_sha256(first n bytes after the length)", hashlib.sha256(hb).hexdigest())
print("tensors", len(h), "dtypes", dict(collections.Counter(v["dtype"] for v in h.values())))
print("data_bytes", max(v["data_offsets"][1] for v in h.values()))
if meta:
    print("metadata", json.dumps({k: (v if len(str(v)) < 300 else str(v)[:300] + "...") for k, v in meta.items()}, indent=1))
if "--lora" in sys.argv:
    ranks = collections.Counter(); blocks = collections.Counter(); kinds = collections.Counter(); other = []
    for k, v in h.items():
        m = re.match(r"diffusion_model\.(.*)\.lora_([AB])\.weight$", k)
        if not m:
            other.append(k); continue
        if m.group(2) == "A":
            ranks[v["shape"][0]] += 1
            name = m.group(1)
            b = re.match(r"(.*?blocks\.\d+)\.(.*)", name)
            blocks[b.group(1) if b else name] += 1
            kinds[re.sub(r"blocks\.\d+", "blocks.N", name)] += 1
    print("lora ranks (rank: layers)", dict(ranks))
    print("not lora_A/lora_B keys", other[:20], len(other))
    print("layers per block:")
    for k, c in sorted(blocks.items(), key=lambda x: (re.sub(r"\d+", "", x[0]), int((re.findall(r"\d+", x[0]) or [0])[-1]))): print(" ", k, c)
    print("layer kinds:")
    for k, c in sorted(kinds.items()): print(" ", k, c)
