"""mkref1663.py <the reference's text-state.pt> <out file>: the CPU reference's encoder output (task 1542, the authors'
code, fp32) as a plain file the device driver can load: {"prompt_embeds": [L, D] float32, "text_token_tags": [L]}.
For the stage check of task 1663 (drive1663.py, job j2s)."""
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp1663 as C  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
e, t = C.text_parts(C.load(os.path.dirname(src), os.path.basename(src)))
if e is None or t is None or e.shape[0] != t.shape[0] or not bool(torch.isfinite(e).all()):
    sys.exit("mkref1663: no usable prompt_embeds and tags in %s" % src)
os.makedirs(os.path.dirname(dst), exist_ok=True)
torch.save({"prompt_embeds": e.float().contiguous(), "text_token_tags": t.long().contiguous()}, dst + ".tmp")
os.replace(dst + ".tmp", dst)
h = hashlib.sha256(open(dst, "rb").read()).hexdigest()[:16]
n = e.float().norm(dim=1)
print("MKREF1663 OK %s rows %d width %d, %d bytes, sha256 %s, largest row norms %s"
      % (dst, e.shape[0], e.shape[1], os.path.getsize(dst), h,
         ", ".join("%d: %.0f" % (int(i), float(n[i])) for i in n.argsort(descending=True)[:5])))
