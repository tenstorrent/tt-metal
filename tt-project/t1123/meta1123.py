"""meta1123.py <adapter.safetensors>...: tensors, LoRA ranks, alpha tensors and __metadata__ of each adapter file (header only)."""
import json, struct, sys
for p in sys.argv[1:]:
    with open(p, "rb") as f:
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    md = h.pop("__metadata__", {})
    ranks = {}
    for k, v in h.items():
        if "lora_A" in k or "lora_down" in k:
            ranks[v["shape"][0]] = ranks.get(v["shape"][0], 0) + 1
    alphas = [k for k in h if k.endswith(".alpha")]
    print(p.split("/")[-1], "| tensors", len(h), "| ranks", ranks, "| alpha tensors", len(alphas), "| metadata", {k: (v[:80] if isinstance(v, str) else v) for k, v in md.items()})
