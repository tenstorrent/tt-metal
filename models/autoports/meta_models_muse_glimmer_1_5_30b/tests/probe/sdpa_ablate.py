"""Step times of the decode program with parts of the attention's compute left out. args: ctx=4096,32768 [rows=16]
[groups=N: the speculation lane, requests of N rows] then variants,
each a comma list of NAME=VALUE (without MUSE_), e.g. NOKV=1,ABL=3 or - for the program as it is."""
import os, sys
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests import test_decode_model as T
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_decode_model import load, timing
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

if __name__ == "__main__":
    a = sys.argv[1:]; ctxs, rows, kw = [4096, 32768], [16], {}
    while "=" in a[0] and a[0].split("=")[0] in ("ctx", "rows", "groups"):
        k, v = a.pop(0).split("="); v = [int(x) for x in v.split(",")]
        if k == "groups":
            kw, T.SIZE = dict(groups=True, taps=True), v[0]
        else:
            ctxs, rows = (v, rows) if k == "ctx" else (ctxs, v)
    ck = L.Checkpoint(); mesh = open_mesh()
    try:
        m = load(mesh, ck)
        for v in a:
            env = {"MUSE_" + x.split("=")[0]: x.split("=")[1] for x in v.split(",")} if v != "-" else {}
            os.environ.update(env); print("VARIANT", v, flush=True)
            try:
                timing(mesh, m, rows, 256, ctxs, kw)
            finally:
                for k in env:
                    del os.environ[k]
    finally:
        close_mesh(mesh)
