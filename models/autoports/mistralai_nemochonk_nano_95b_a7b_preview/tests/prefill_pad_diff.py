"""Where does bucket padding change the prefill? prefill_len2: a 1100-token prompt padded to 1280 rows (buckets) vs
1120 rows (32-row padding) gave last-logit KL 1.1e-2 (greedy identical), while 300+1500 gave 7e-4. Records every
sublayer output after its all-reduce (the replicated [T, 3072] update, real rows only) in both modes and prints the
relative error per sublayer, so the first sublayer that diverges is visible. Also a third mode: padded to 2048.
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_pad_diff [n]"""
import os
import sys

import torch

import ttnn

from ..tt import model as model_mod
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1100
    mesh = open_mesh()
    try:
        with heartbeat("prefill_pad_diff"):
            g = NemoGenerator(mesh, max_batch=1, max_seq_len=65536)
            g.allocate_caches(320)
        pt = torch.arange(0, 320, dtype=torch.int32)
        ids = torch.randint(1000, 100000, (n,), generator=torch.Generator().manual_seed(0))
        orig_ar = model_mod.all_reduce
        orig_pad = model_mod.prefill_pad
        rec = []

        def ar(t, *a, **k):
            out = orig_ar(t, *a, **k)
            rec.append(ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(-1, out.shape[-1])[:n].clone())
            return out

        model_mod.all_reduce = ar
        runs = {}
        for name, padf in (("pad32", lambda T: max(32, (T + 31) // 32 * 32)), ("bucket", orig_pad),
                           ("pad2048", lambda T: 2048)):
            model_mod.prefill_pad = padf
            rec.clear()
            h = g.model.prefill_row(ids, 0, 0, pt, want_hidden=True)
            hl = ttnn.to_torch(ttnn.get_device_tensors(h)[0]).float().flatten()
            runs[name] = (list(rec), hl)
            print(f"RES mode {name}: Tp {padf(n)}, {len(rec)} sublayers", flush=True)
        model_mod.all_reduce, model_mod.prefill_pad = orig_ar, orig_pad
        kinds = []
        for b in g.model.blocks:
            kinds.append(f"b{b.idx}.{b.mixer}")
            if b.ffn != "none":
                kinds.append(f"b{b.idx}.{b.ffn}")
        base = runs["pad32"][0]
        for other in ("bucket", "pad2048"):
            o = runs[other][0]
            first = None
            for i, (a, c) in enumerate(zip(base, o)):
                rel = float((a - c).norm() / (a.norm() + 1e-30))
                rowmax = float(((a - c).norm(dim=-1) / (a.norm(dim=-1) + 1e-30)).max())
                tag = kinds[i] if i < len(kinds) else str(i)
                if first is None and rel > 2e-2:
                    first = tag
                print(f"RES {other} vs pad32 {tag:>12}: rel {rel:.3e} worst-row rel {rowmax:.3e}", flush=True)
            hb, ho = runs["pad32"][1], runs[other][1]
            print(f"RES {other} vs pad32 final hidden rel {float((hb - ho).norm() / hb.norm()):.3e}; first sublayer "
                  f"over 2e-2: {first}", flush=True)
        bb, b2 = runs["bucket"][0], runs["pad2048"][0]
        worst = max(float((a - c).norm() / (a.norm() + 1e-30)) for a, c in zip(bb, b2))
        print(f"RES bucket vs pad2048 worst sublayer rel {worst:.3e}", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
