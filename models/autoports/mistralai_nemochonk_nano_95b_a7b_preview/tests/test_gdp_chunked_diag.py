"""Chunked GDP prefill diagnostics: one chunk (T=32, zero state); the phase-1 outputs W, U0, A, B read back from the
device and compared per head with their exact values (chunked_ref.chunk_parts), plus o."""
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import chunked_ref as cr  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import ChunkedGdr  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.decode import GdpState  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_gdp_chunked import inputs, to_dev  # noqa: E402


def tiles(x, first, rows, cols):
    """[rows*32, cols*32] matrix from row-major tiles first.. of a [N*32, 32] tile column."""
    t = x[first * 32:(first + rows * cols) * 32].reshape(rows, cols, 32, 32)
    return t.permute(0, 2, 1, 3).reshape(rows * 32, cols * 32)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    import os
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*(int(x) for x in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))))
    T = 32
    q, k, v, glog, beta = inputs(T, 0)
    st = GdpState(mesh, 3)
    gdr = ChunkedGdr(mesh)
    gdr.keep = True
    o = gdr(*to_dev(mesh, q, k, v, glog, beta), st, 1, 0)
    d0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()  # noqa: E731
    wy = d0(gdr.kept[0]).reshape(-1, 32)
    od = d0(o).reshape(T, -1)
    for h in range(6):
        ref = cr.chunk_parts(q[:, h].double(), k[:, :, h].double(), v[:, :, h].double(), glog[:, h].double(),
                             beta[:, :, h].double())
        base = h * 42
        got = dict(A=tiles(wy, base, 4, 4), B=tiles(wy, base + 16, 4, 2), W=tiles(wy, base + 24, 3, 4),
                   U0=tiles(wy, base + 36, 3, 2))
        o_r, _ = cr.sequential(q[:, h].double(), k[:, :, h].double(), v[:, :, h].double(), glog[:, h].double(),
                               beta[:, :, h].double())
        gain = lambda a, b: ((a * b).sum() / (b * b).sum()).item()  # noqa: E731
        msg = " ".join(f"{n} {rel(got[n], ref[n]):.2e}" for n in ("W", "U0", "A", "B"))
        print(f"[diag] head {h}: {msg} | A-diag err {rel(got['A'].diagonal(), ref['A'].diagonal()):.2e} gain B {gain(got['B'], ref['B']):.5f} | "
              f"gain W {gain(got['W'], ref['W']):.5f} U0 {gain(got['U0'], ref['U0']):.5f} | "
              f"o {rel(od[:, h * 64:(h + 1) * 64], o_r):.2e} gain {gain(od[:, h * 64:(h + 1) * 64], o_r):.5f}",
              flush=True)
    # per-sub-step-block errors of W for head 0 (rows j*32 + t)
    ref = cr.chunk_parts(q[:, 0].double(), k[:, :, 0].double(), v[:, :, 0].double(), glog[:, 0].double(),
                         beta[:, :, 0].double())
    Wd = tiles(wy, 24, 3, 4)
    for j in range(3):
        r = slice(j * 32, (j + 1) * 32)
        print(f"[diag] head 0 W block j={j}: {rel(Wd[r], ref['W'][r]):.2e}; U0 {rel(tiles(wy, 36, 3, 2)[r], ref['U0'][r]):.2e}",
              flush=True)
    print("[diag] done", flush=True)


if __name__ == "__main__":
    main()
