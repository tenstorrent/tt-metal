"""One launch of the FFN half layer with the dump: every stage against the goldens, and the sync words."""
import sys, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.decode import Decode
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_decode_ffn import golden, check, ROOT

l = 0; ck = L.Checkpoint(); mesh = open_mesh()
try:
    m = L.upload(mesh, lambda: L.layer_tensors(ck, l)["M"], "bfp8", f"{ROOT}tt_cache/l{l:02d}.M")
    w = ck.layer(l, "post_feedforward_layernorm")
    dec = Decode(mesh, [{"M": m}], w[None], ring_kb=380, dump=True)
    x, gate, up, gated, down, y = golden(l, "resid_mid", "ffn_gate", "ffn_up", "ffn_gated", "ffn_down", "output")
    pos = torch.linspace(0, len(x) - 1, 16).long()
    x, gate, up, gated, down, y = (t[pos] for t in (x, gate, up, gated, down, y))
    w0 = dec.words()
    dec.set_x(x)
    print("DBG loading x leaves the sync words alone:", torch.equal(w0, dec.words()))
    print("DBG x loaded exactly:", torch.equal(dec.get_x()[0], x))
    dec.run(); ttnn.synchronize_device(mesh)
    D = dec.dumped(); full = lambda t: t.permute(1, 0, 2).reshape(16, -1)
    inv_x = (x.pow(2).mean(-1) + 1e-5).rsqrt(); inv_y = (down.pow(2).mean(-1) + 1e-8).rsqrt()
    err = lambda a, b: f"{((a - b).norm() / b.norm()).item():.2e} (gain {((a * b).sum() / (b * b).sum()).item() - 1:+.1e})"
    print("DBG w", err(full(D["w"][0])[0], 1 + w))
    for i, (n, ref) in enumerate((("1/rms x", inv_x), ("1/rms y", inv_y))):
        print("DBG", n, "all cores equal", bool((D["inv"][:, :, i] == D["inv"][0, 0, i]).all()), err(D["inv"][0, 0, i], ref), D["inv"][0, 0, i, :3].tolist(), ref[:3].tolist())
    for c in range(4):
        s = slice(4992 * c, 4992 * c + 4992)
        for n, ref in (("gate", gate), ("up", up)):
            g = D[n][c]; r = (ref[:, s] / inv_x[:, None]).reshape(16, 26, 192).permute(1, 0, 2)
            e = [((g[k] - r[k]).norm() / r[k].norm()).item() for k in range(26)]
            print(f"DBG chip {c} {n} unnormed per stream:", " ".join(f"{v:.0e}" for v in e))
        part = torch.stack([gated[:, 4992 * k : 4992 * k + 4992] @ ck.layer(l, "mlp.down_proj").T[4992 * k : 4992 * k + 4992] for k in range(4)])
        print(f"DBG chip {c} partials landed from chips 0-3:", " ".join(err(D["land"][c, :, k].permute(1, 0, 2).reshape(16, -1), part[k]) for k in range(4)))
    print("DBG sum y", err(full(D["y"][0]), down))
    check("out", dec.get_x()[0], y, x)
    W = dec.words(); st = [dec.cores.index(c) for c in dec.st]; hub = [dec.cores.index(c) for c in ((5, 0), (6, 0))]
    for c in range(4):
        print(f"DBG chip {c} act flags min/max over cores {W[c][st][:, :26].min()}/{W[c][st][:, :26].max()}, inv {W[c][st][:, 26].unique().tolist()}, land {W[c][st][:, 28:32].unique(dim=0).tolist()}, state {W[c][st][:, 56:60].unique(dim=0).tolist()}")
        print(f"DBG chip {c} hubs ready {W[c][hub, 32].tolist()} prod {W[c][hub][:, 33:46].tolist()} brisc state {W[c][hub][:, 48:50].tolist()}")
finally:
    close_mesh(mesh)
