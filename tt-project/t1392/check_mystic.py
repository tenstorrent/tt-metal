#!/usr/bin/env python3
"""check_mystic.py <mystic1392.py> <base transformer dir> <adapter file> <sys.path entry>...   (task #1392 part B, CPU only, python -I)

Runs mystic_deltas() over the Mystic V5 file and compares every key and shape with the base H3 transformer's shard
headers; counts the adapter's keys that are not LoRA factors (dense edits). The Mystic file is read with safetensors only.
"""
import glob, importlib.util, sys
sys.path[:0] = sys.argv[4:]
from safetensors import safe_open
spec = importlib.util.spec_from_file_location("mystic1392", sys.argv[1]); my = importlib.util.module_from_spec(spec); spec.loader.exec_module(my)
shapes = {}
for p in sorted(glob.glob(sys.argv[2] + "/*.safetensors")):
    with safe_open(p, "pt") as f:
        for k in f.keys():
            shapes[k] = tuple(f.get_slice(k).get_shape())
n = bad = 0; seen = set(); amax = 0.0; show = {}
for k, d in my.mystic_deltas():
    n += 1; seen.add(k); amax = max(amax, float(d.abs().max()))
    if shapes.get(k) != tuple(d.shape):
        bad += 1; print("BAD", k, tuple(d.shape), shapes.get(k))
    if k.endswith(("transformer_blocks.0.attn.to_q.weight", "transformer_blocks.49.ff.net.0.proj.weight", "audio_proj_out.weight")):
        show[k] = "%s mean|d| %.3e" % (tuple(d.shape), float(d.abs().mean()))
with safe_open(sys.argv[3], "pt") as f:
    ak = list(f.keys()); meta = f.metadata()
dense = [k for k in ak if "lora" not in k.lower()]
print("mystic: %d deltas, %d distinct, expected %d, bad %d, base keys %d, max|d| %.3e" % (n, len(seen), my.MYSTIC_KEYS, bad, len(shapes), amax))
for k, v in show.items():
    print("  ", k, v)
print("adapter: %d keys, %d not LoRA factors %s, metadata %s" % (len(ak), len(dense), dense[:4], {k: str(v)[:40] for k, v in (meta or {}).items()}))
sys.exit(0 if n == len(seen) == my.MYSTIC_KEYS and not bad else 1)
