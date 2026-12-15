# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""No-device tests of the G0 tap capture (``ttnn/prefill/g0_tap.py`` + the three guarded calls in ``sp4.chunk_body``).

A token-local toy network (HC read = weighted stream sum, mixer / routed = per-row maps, no PLE) runs through ``chunk_body`` + ``drive_mesh`` on ONE "mesh" view
(full tensors; ``read_all`` concatenates the 4 per-device row blocks like ``Sp4Ops`` does).  Token-local => the chunked, padded run must equal the unchunked
reference exactly: the saved A / B taps, the real-row truncation, the multi-request files, and the OFF path (no ``g0_tap`` attribute / ``None`` / armed) leaves the seam stream
and the final residual bit-identical.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -q <this file>
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import g0_tap, sp4

H, LAYERS, TAPS = 8, 6, (1, 3)  # taps 1 and 3: A reads at layers 2 and 4, B after layers 1 and 3
V = 50


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class W:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g) * 0.3  # noqa: E731
        self.table = r(V, H)
        self.g = r(LAYERS, 2, 4)  # per layer: attn / mlp stream weights
        self.wm, self.we = r(LAYERS, H, H), r(LAYERS, H, H)


def hc_read(w, li, which, R):
    g = w.g[li, 0 if which == "attn" else 1].reshape(1, 4, 1, 1)
    return (R * g).sum(1, keepdim=True), torch.sigmoid(R.mean(-1, keepdim=True))


def hc_write(R, out, coef):
    return R + coef * out


def reference(w, ids):
    """Unsharded, unchunked: (A [LAYERS+1 index: A at layer li], B at layer li, final R)."""
    n = len(ids)
    R = w.table[ids].reshape(1, 1, n, H).repeat(1, 4, 1, 1)
    A, B = {}, {}
    for li in range(LAYERS):
        block, coef = hc_read(w, li, "attn", R)
        A[li] = block[0, 0]
        R = hc_write(R, block @ w.wm[li], coef)
        block, coef = hc_read(w, li, "mlp", R)
        R = hc_write(R, block @ w.we[li], coef)
        B[li] = R[0].float().mean(0)
    return A, B, R


class Layer:
    kind = "gdn"

    def __init__(self, w, li):
        self.w, self.li = w, li

    def hc_read(self, which, R):
        return hc_read(self.w, self.li, which, R)

    def mixer(self, x_full, ctx, carry):
        return x_full @ self.w.wm[self.li]

    def shared(self, block):
        return block * 0

    def routed(self, x_full, ctx):
        return x_full @ self.w.we[self.li]

    def combine(self, reduced, shared):
        return reduced + shared

    def hc_write(self, which, out, R, coef):
        return hc_write(R, out, coef)


class MeshTensor:
    """A tensor on the 'mesh': ``per_device`` = the 4 row blocks (what ``MeshIO.read(t, d)`` returns)."""

    def __init__(self, t):
        self.t = t

    def per_device(self, k=4):
        return list(self.t.chunk(k, dim=2))


class Ops:
    ple = None
    ple_layer = None

    def __init__(self, w, with_attr=None):
        self.w = w
        self.layer_ids = tuple(range(LAYERS))
        self.layers = [Layer(w, i) for i in range(LAYERS)]
        self.final = None
        if with_attr != "absent":
            self.g0_tap = with_attr  # None (off) or a G0Tap

    def stage(self, plan, ci):
        return torch.as_tensor(ci.tokens)

    def embed(self, staged):
        return self.w.table[staged].reshape(1, 1, -1, H).repeat(1, 4, 1, 1)

    def take_row(self, R, row):
        self.final = R
        return R[..., row : row + 1, :]

    def head(self, row, binding):
        return row

    def finish_head(self, gathered, row, binding):
        return 0, {}


def read_all(t):
    return torch.cat(MeshTensor(t).per_device(), dim=2)


def run(ops, ids, chunk, user=0, seams=None):
    """prefill ``ids`` chunk by chunk through ``chunk_body`` on one mesh view; returns ``ops.final`` after every chunk (set by the last chunk's ``take_row``)."""
    plans = d.plan_chunks(len(ids), chunk)
    carries = [None] * LAYERS
    st = sp4.ChunkState(carries, None)
    finals = []
    for c in plans:
        toks = np.full(c.n_pad, 0, dtype=np.int64)
        toks[: c.n_real] = ids[c.start : c.end]
        ci = d.ChunkInputs(c, toks, None)
        plan = sp4.ShardPlan(c, 4)
        gen = sp4.chunk_body(ops, ci, plan, d.Binding("r0", user, 0, 0), st)

        def resolve(seam):
            if seams is not None:
                seams.append((seam.kind, seam.layer, seam.block, seam.payload.clone()))
            return seam.payload

        sp4.drive_mesh(gen, resolve)
        finals.append(ops.final)
    return finals


def load(path):
    return torch.load(path, weights_only=True)  # the evaluator (g0/eval_al.py) loads with weights_only=True


@pytest.mark.parametrize("n,chunk", [(300, 128), (128, 128), (129, 128), (37, 128), (512, 256)])
def test_taps_equal_the_unchunked_reference_and_drop_pad_rows(tmp_path, n, chunk):
    w = W()
    ids = np.random.default_rng(n).integers(1, V, n)
    A, B, _ = reference(w, ids)
    tap = g0_tap.G0Tap(str(tmp_path), read_all, taps=TAPS, log=lambda s: None)
    run(Ops(w, tap), ids, chunk, user=2)
    out = load(tmp_path / "u02.pt")
    assert out["n"] == n and out["user"] == 2 and out["taps"] == TAPS
    assert torch.equal(out["ids"], torch.as_tensor(ids))
    assert out["A"].shape == (len(TAPS), n, H) and out["A"].dtype == torch.bfloat16
    assert out["B"].shape == (len(TAPS), n, H) and out["B"].dtype == torch.bfloat16
    for s, k in enumerate(TAPS):
        assert torch.equal(out["A"][s], A[k + 1].to(torch.bfloat16)), (
            "A",
            k,
        )  # tap k = the hc_read("attn") block of layer k+1
        assert torch.equal(out["B"][s], B[k].to(torch.bfloat16)), (
            "B",
            k,
        )  # tap k = stream mean after layer k's mlp write
    assert not (tmp_path / "u02.pt.tmp").exists()


def test_off_path_is_bit_identical(tmp_path):
    """no ``g0_tap`` attribute (the code before the hook), ``g0_tap = None`` (the shipped default) and an armed tap: the same seam stream and the same final residual."""
    w = W()
    ids = np.random.default_rng(5).integers(1, V, 300)
    tap = g0_tap.G0Tap(str(tmp_path), read_all, taps=TAPS, log=lambda s: None)
    runs = []
    for attr in ("absent", None, tap):
        seams = []
        finals = run(Ops(w, attr), ids, 128, seams=seams)
        runs.append((seams, finals))
    base_seams, base_finals = runs[0]
    assert (
        len(base_seams) == 2 * 2 * LAYERS * 3 + 2 * 0 + 2
    )  # (ag + rs) x (attn + mlp) x layers x chunks + bcast + candidate_gather
    for seams, finals in runs[1:]:
        assert [s[:3] for s in seams] == [s[:3] for s in base_seams]
        assert all(torch.equal(a[3], b[3]) for a, b in zip(seams, base_seams))
        assert torch.equal(finals[-1], base_finals[-1])  # the final residual (``take_row`` runs on the last chunk only)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["u00.pt"]  # only the armed run wrote a file


def test_two_users_two_files_and_a_repeat_overwrites(tmp_path):
    w = W()
    tap = g0_tap.G0Tap(str(tmp_path), read_all, taps=TAPS, log=lambda s: None)
    ops = Ops(w, tap)
    ids0, ids1 = np.random.default_rng(1).integers(1, V, 200), np.random.default_rng(2).integers(1, V, 90)
    run(ops, ids0, 128, user=0)
    run(ops, ids1, 128, user=1)
    run(ops, ids1, 128, user=0)  # a new request on lane 0 replaces u00.pt
    assert torch.equal(load(tmp_path / "u00.pt")["ids"], torch.as_tensor(ids1))
    assert torch.equal(load(tmp_path / "u01.pt")["ids"], torch.as_tensor(ids1))
    assert load(tmp_path / "u00.pt")["n"] == 90


def test_resume_without_an_open_request_or_a_gap_raises(tmp_path):
    w = W()
    tap = g0_tap.G0Tap(str(tmp_path), read_all, taps=TAPS, log=lambda s: None)
    ci = lambda start, last: d.ChunkInputs(
        d.Chunk(0, start, 128, 128, last), np.zeros(128, dtype=np.int64), None
    )  # noqa: E731
    b = d.Binding("r0", 0, 0, 0)
    with pytest.raises(RuntimeError, match="without an open request"):  # allow-pytest.raises: --noconftest
        tap.begin(ci(128, False), b)
    tap.begin(ci(0, False), b)
    tap.end_chunk()
    with pytest.raises(RuntimeError, match="rows captured"):  # allow-pytest.raises: --noconftest
        tap.begin(ci(256, True), b)


def test_from_env(tmp_path, monkeypatch):
    monkeypatch.delenv(g0_tap.ENV, raising=False)
    assert g0_tap.from_env(read_all) is None
    monkeypatch.setenv(g0_tap.ENV, str(tmp_path / "x" / "taps"))
    t = g0_tap.from_env(read_all, log=lambda s: None)
    assert t.taps == (19, 23, 27, 31, 35) and (tmp_path / "x" / "taps").is_dir()


def test_sp4_ops_default_is_off(monkeypatch):
    ttnn_ops = pytest.importorskip("models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.sp4_dev")
    assert ttnn_ops.Sp4Ops.g0_tap is None
