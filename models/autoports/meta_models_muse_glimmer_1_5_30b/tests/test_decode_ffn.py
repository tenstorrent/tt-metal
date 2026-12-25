"""The fused FFN half layer against the fp32 goldens (resid_mid -> output), 16 token positions as 16 users."""
import os, sys, torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.decode import Decode
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

ROOT = os.path.expanduser("~/bringup-muse-opus56/work/")


def golden(l, *keys, which="short"):
    with safe_open(f"{ROOT}ref/goldens/{which}/layer_{l:02d}.safetensors", "pt") as f:
        return [f.get_tensor(k).float() for k in keys]


def check(name, got, want, base=None):
    """relative error and least-squares gain; with `base` also of the part added to it"""
    e = lambda g, w: ((g - w).norm() / w.norm()).item()
    k = lambda g, w: ((g * w).sum() / (w * w).sum()).item() - 1
    s = f"{name}: rel err {e(got, want):.2e} gain {k(got, want):+.1e}"
    if base is not None:
        s += f" | update: rel err {e(got - base, want - base):.2e} gain {k(got - base, want - base):+.1e}"
    print("FFN " + s, flush=True)
    return e(got, want)


if __name__ == "__main__":
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    layers = [int(a) for a in sys.argv[2:]] or [0, 3]
    ck = L.Checkpoint(); mesh = open_mesh(); ok = True
    try:
        for l in layers:
            m = L.upload(mesh, lambda: L.layer_tensors(ck, l)["M"], "bfp8", f"{ROOT}tt_cache/l{l:02d}.M")
            dec = Decode(mesh, [{"M": m}], ck.layer(l, "post_feedforward_layernorm")[None], rows=rows, valid=rows)
            x, y = golden(l, "resid_mid", "output")
            pos = torch.linspace(0, len(x) - 1, 16).long()[-rows:]
            for rep in range(2):
                dec.set_x(x[pos]); dec.run(); ttnn.synchronize_device(mesh)
                g = dec.get_x()
                same = all(torch.equal(g[0], g[c]) for c in range(1, 4))
                ok &= check(f"rows {rows} layer {l} run {rep} replicas equal {same}", g[0], y[pos], x[pos]) < 0.02 and same
            k = dec.marks()[0].double() / 1350; t0 = k[:, 0, 0].min()
            for r, nm in enumerate(("brisc", "ncrisc", "trisc")):
                n = (2, 11, 7)[r]
                print(f"FFN marks {nm} max us " + " ".join(f"{(k[:, r, i].max() - t0).item():.1f}" for i in range(n)), flush=True)
    finally:
        close_mesh(mesh)
    print("FFN", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
