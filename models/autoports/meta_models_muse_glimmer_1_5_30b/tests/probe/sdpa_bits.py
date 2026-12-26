"""Logits of the 16-row decode program at many depths, saved to a file; with a second file: compares them bit for bit.
args: OUT.pt [OTHER.pt]"""
import os, sys, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_decode_model import load
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

POS = {"4K": [4200 - 3 * i for i in range(16)], "32K": [32800 - 3 * i for i in range(16)], "300K": [300000 - 37 * i for i in range(16)],
       "mixed": [131000, 90000, 700000, 5000, 200, 131071, 65000, 31000, 1000000, 8191, 8192, 520000, 99000, 40000, 128, 131000]}  # fmt: skip

if __name__ == "__main__":
    ck = L.Checkpoint(); mesh = open_mesh(); g = torch.Generator().manual_seed(3); out = {}
    try:
        dec = D.Decode(mesh, **load(mesh, ck), rows=16, valid=16, max_blocks=8192)
        ids = torch.randint(1000, 190000, (4096,), generator=g).tolist()
        dec.set_table(torch.arange(128).reshape(16, 8))
        for p in range(512):  # the pool: blocks 8 i .. 8 i + 3 hold K, V of random tokens
            dec.set_pos([p] * 16) if p == 0 else None
            dec.set_tokens([ids[(p + 131 * u) % 4096] for u in range(16)]); dec.run()
        used = (torch.arange(16)[:, None] * 8 + torch.arange(4)).reshape(-1)
        for name, pos in POS.items():
            t = used[torch.randint(0, 64, (16, 8192), generator=g)]
            for u in range(16):
                t[u, pos[u] // 128] = 140 + u
            dec.set_table(t); dec.set_pos(pos); dec.set_tokens(ids[:16]); dec.run(); dec.export_logits()
            out[name] = dec.host_logits(); print("finite", name, bool(out[name].isfinite().all()), flush=True)
    finally:
        close_mesh(mesh)
    torch.save(out, sys.argv[1])
    if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
        old = torch.load(sys.argv[2])
        for n, x in out.items():
            y = old[n]; print(f"OUT {n}: rows equal {sum(torch.equal(a, b) for a, b in zip(x, y))} of 16, largest difference {(x - y).abs().max():.4g}", flush=True)
