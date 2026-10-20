"""Write a copy of the LTX-2.5 conv VAE split file with every key prefixed 'vae.' (ltx-rt's loaders read only vae.*;
the fix 63e54d98036 is on t48 only). Same tensors and metadata. Usage: python -I makevaeprefix.py <in> <out>"""
import sys
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = sys.argv[1:3]
with safe_open(src, framework="pt") as f:
    meta = f.metadata() or {}
    tensors = {(k if k.startswith("vae.") else "vae." + k): f.get_tensor(k) for k in f.keys()}
save_file(tensors, dst + ".part", metadata=meta)
import os

os.replace(dst + ".part", dst)
print(f"wrote {dst}: {len(tensors)} tensors")
