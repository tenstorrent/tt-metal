# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Z5 (coordinator 12-03: "P's compressed RoPE tables (_crope) read from rel7's tables, like ROPE_SRC does for the plain ones"),
step 1, the CPU proof: P's CompressRope table of ratio r (row j = the rotation of compressed row j = position r j, ROPE_IMPL=on pair
order, uploaded bf16) equals rel7's CompactRope "yarn" rows (the compressed layers' table: precompute_freqs_cis with
compress_rope_theta / original_seq_len, rope_tables' pair repeat, uploaded bf16) at positions r j, BIT FOR BIT, for every compression
ratio of the checkpoint, over P's whole table (1M positions). P's side is P's own code (CompressRope.__init__ under a mock ttnn, its
uploads captured); rel7's side is rel7's own code (reference/ref_layer's checkpoint model module, tt/attention.rope_tables). CPU only.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
import types
from unittest import mock

import pytest
import torch

CKPT = os.environ.get("PSTORE_CKPT", "/mnt/tt-data/ssinghal/deepseek-v41-flash-1017")
MAX_SEQ = int(os.environ.get("PSTORE_CROPE_MAXSEQ", "1044480"))
PTT = "models.demos.deepseek_v41_flash_d_p.tt"
TORCH_VERSION = torch.__version__  # (torch stays imported across the module swaps)

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(CKPT, "inference", "model.py")), reason=f"no checkpoint at {CKPT}"
)


class _MockTTNN(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name == "ttnn" or name.startswith("ttnn."):
            return importlib.util.spec_from_loader(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name)
        m.__path__, m.__spec__, m.__name__ = [], spec, spec.name
        return m

    def exec_module(self, module):
        pass


@pytest.fixture
def P(monkeypatch):
    saved, path0 = dict(sys.modules), list(sys.path)

    def ours(k):  # (pure-python modules this test may (re)import under the mock ttnn: dropped / restored afterwards)
        return k in ("ttnn", "kernel", "dsv41_model") or k.startswith(("ttnn.", "models.demos."))

    for k in [k for k in sys.modules if ours(k)]:
        del sys.modules[k]
    finder = _MockTTNN()
    sys.meta_path.insert(0, finder)
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import compressor, kv

        yield types.SimpleNamespace(C=compressor, kv=kv)
    finally:
        sys.meta_path.remove(finder)
        for k in [k for k in sys.modules if ours(k)]:
            del sys.modules[k]
        sys.modules.update({k: v for k, v in saved.items() if ours(k)})
        sys.path[:] = path0


def _rel7_yarn(max_pos):
    """rel7's compressed-layer table, as rel7 builds it: loader.rope_freqs (precompute_freqs_cis of the checkpoint's model, compress
    theta, original_seq_len) -> attention.rope_tables (pair repeat) -> CompactRope's bf16 upload of the 64 rotated columns
    """
    from models.demos.blackhole.deepseek_v41_flash.reference import ref_layer as R
    from models.demos.blackhole.deepseek_v41_flash.tt.attention import rope_tables

    old = (R.CKPT_DIR, R._model_module)
    R.CKPT_DIR, R._model_module = CKPT, None
    try:
        mod, args = R.load_model_module(), R.model_args()
        fc = mod.precompute_freqs_cis(
            args.rope_head_dim,
            max_pos,
            args.original_seq_len,
            args.compress_rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
        )
    finally:
        R.CKPT_DIR, R._model_module = old
    c, s = rope_tables(fc)
    return c.to(torch.bfloat16), s.to(torch.bfloat16)


def test_compress_rope_equals_rel7_yarn_rows(P, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config

    monkeypatch.setenv("DS41_ROPE_IMPL", "on")
    P.C.settings.refresh()
    cfg = Config.from_dir(CKPT)
    ratios = sorted({cfg.ratio(i) for i in range(cfg.n_layers) if cfg.ratio(i)})
    assert ratios, "no compressed layer"
    rel_c, rel_s = _rel7_yarn(MAX_SEQ)
    report = {}
    for r in ratios:
        probe = next(i for i in range(cfg.n_layers) if cfg.ratio(i) == r)
        ups = []
        monkeypatch.setattr(
            P.C, "_upload", lambda mesh, t, dtype, layout, dims=None: ups.append((t.clone(), dtype)) or t
        )
        monkeypatch.setattr(P.C, "rot_mats", lambda mesh: (None, None))
        cr = P.C.CompressRope(mock.MagicMock(name="mesh"), P.kv.rope_freqs(cfg, probe), MAX_SEQ, r)
        assert cr.stock and len(ups) == 2, (cr.stock, len(ups))
        (c2, dc), (s2, ds) = ups
        assert dc is P.C.ttnn.bfloat16 and ds is P.C.ttnn.bfloat16
        J = cr.rows_max
        pos = torch.arange(J) * r
        assert int(pos[-1]) < rel_c.shape[0], (int(pos[-1]), rel_c.shape[0])
        pc = c2.reshape(J, -1).to(torch.bfloat16)  # (the upload's dtype: bf16)
        ps = s2.reshape(J, -1).to(torch.bfloat16)
        assert pc.shape[-1] == rel_c.shape[-1] == 64, (pc.shape, rel_c.shape)
        dc_ = int((pc.view(torch.int16) != rel_c[pos].view(torch.int16)).sum())
        ds_ = int((ps.view(torch.int16) != rel_s[pos].view(torch.int16)).sum())
        report[r] = dict(rows=J, cos_mismatches=dc_, sin_mismatches=ds_)
    print(f"pone Z5 CPU proof: {report}")
    assert all(v["cos_mismatches"] == 0 and v["sin_mismatches"] == 0 for v in report.values()), report


@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.parametrize("g0", [0, 640, 2560 + 1280])
def test_shared_compress_rope_rows_map_to_positions(P, monkeypatch, r, g0):
    """SharedCompressRope.rows(g0, n): mesh row q gets compressed rows [g0 + q m, g0 + (q + 1) m) (m = n / sp, CompressRope's split) =
    rel7's rows at positions r (g0 + q m + b), through ONE strided page copy a table (s0 = r g0, blocks of one page, stride r, mesh row
    offset r m); refuses a table too short for the ratio's rows"""
    monkeypatch.setenv("DS41_ROPE_IMPL", "on")
    monkeypatch.setenv("DS41_POS_DYNAMIC", "on")
    P.C.settings.refresh()
    tt = P.C.ttnn
    sp, max_seq, n = 4, 8192 * r, 1280
    npos = max_seq + 64
    host = {
        k: (torch.arange(npos * 64, dtype=torch.float32).reshape(npos, 64) + (0.5 if k == "sin" else 0.0))
        for k in ("cos", "sin")
    }
    ext = {
        k: types.SimpleNamespace(dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT, shape=(npos, 64), host=v)
        for k, v in host.items()
    }

    class Out:
        def __init__(self, shape):
            self.shape = list(shape)
            self.d = {q: torch.zeros(int(shape[-2]), int(shape[-1])) for q in range(sp)}

    monkeypatch.setattr(tt, "allocate_tensor_on_device", lambda shape, dt, lay, mesh, mc: Out(shape))
    monkeypatch.setattr(tt, "to_layout", lambda t, *a, **k: t)
    monkeypatch.setattr(tt, "Shape", lambda s: list(s))
    calls = []
    from models.demos.deepseek_v41_flash_d_p.tt import page_copy as PC

    def page_copy(src, dst, s0, d0, n_, nb=1, ss=0, ds=0, sp_stride=0):
        calls.append((s0, d0, n_, nb, ss, ds, sp_stride))
        for q in range(sp):
            for b in range(nb):
                for i in range(n_):
                    dst.d[q][d0 + b * ds + i] = src.host[q * sp_stride + s0 + b * ss + i]

    monkeypatch.setattr(PC, "page_copy", page_copy)
    monkeypatch.setattr(P.C, "rot_mats", lambda mesh: (None, None))
    mesh = types.SimpleNamespace(shape=(sp, 8))
    cr = P.C.SharedCompressRope(mesh, ext, max_seq, r)
    c, s = cr._rows(g0, n)
    m = n // sp
    for q in range(sp):
        pos = r * (g0 + q * m + torch.arange(m))
        assert torch.equal(c.d[q], host["cos"][pos]) and torch.equal(s.d[q], host["sin"][pos]), (q, r, g0)
    assert calls == [(r * g0, 0, 1, m, r, 1, r * m)] * 2, calls
    short = {
        k: types.SimpleNamespace(dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT, shape=(max_seq // 2, 64), host=None)
        for k in ext
    }
    if r > 1:
        with pytest.raises(AssertionError, match="rope table holds"):
            P.C.SharedCompressRope(mesh, short, max_seq, r)


@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.parametrize("starts", [(0, 5120), (5120, 10240), (10240, 5120)])
def test_shared_compress_rope_rows_replay_start(P, monkeypatch, r, starts):
    """c9 12-04 (traced != eager): under the chunk scalars (PONE_P_TRACE=1) SharedCompressRope.rows hands page_copy its start r g0 as an
    Ind of the chunk-scalar table (the chunk's token start), not a direct int: a captured call (its arguments frozen) replayed at another
    chunk start reads THAT start's rows (a different row offset); the eager value equals the direct one. Off: a direct int as before.
    """
    monkeypatch.setenv("DS41_ROPE_IMPL", "on")
    monkeypatch.setenv("DS41_POS_DYNAMIC", "on")
    monkeypatch.setenv("PONE_P_TRACE", "1")
    P.C.settings.refresh()
    tt = P.C.ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import chunk_scalars as CS
    from models.demos.deepseek_v41_flash_d_p.tt import indirect as IND
    from models.demos.deepseek_v41_flash_d_p.tt import page_copy as PC

    sp, max_seq, n, chunk = 4, 16384 * r, 1280, 5120
    npos = max_seq + 64
    host = {
        k: (torch.arange(npos * 64, dtype=torch.float32).reshape(npos, 64) + (0.5 if k == "sin" else 0.0))
        for k in ("cos", "sin")
    }
    ext = {
        k: types.SimpleNamespace(dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT, shape=(npos, 64), host=v)
        for k, v in host.items()
    }

    class Out:
        def __init__(self, shape):
            self.shape = list(shape)
            self.d = {q: torch.zeros(int(shape[-2]), int(shape[-1])) for q in range(sp)}

    monkeypatch.setattr(tt, "allocate_tensor_on_device", lambda shape, dt, lay, mesh, mc: Out(shape))
    monkeypatch.setattr(tt, "to_layout", lambda t, *a, **k: t)
    monkeypatch.setattr(tt, "Shape", lambda s: list(s))
    mesh = types.SimpleNamespace(shape=(sp, 8))
    cs = CS.instance(mesh)
    calls = []

    def run(call):  # (a page copy as the device runs it: an Ind evaluated against the table's current words)
        src, dst, s0, d0, n_, nb, ss, ds, sp_stride = call
        v = s0.value(cs.words) if isinstance(s0, IND.Ind) else int(s0)
        for q in range(sp):
            for b in range(nb):
                for i in range(n_):
                    dst.d[q][d0 + b * ds + i] = src.host[q * sp_stride + v + b * ss + i]
        return v

    def page_copy(src, dst, s0, d0, n_, nb=1, ss=0, ds=0, sp_stride=0):
        calls.append((src, dst, s0, d0, n_, nb, ss, ds, sp_stride))
        run(calls[-1])

    monkeypatch.setattr(PC, "page_copy", page_copy)
    monkeypatch.setattr(P.C, "rot_mats", lambda mesh: (None, None))
    cr = P.C.SharedCompressRope(mesh, ext, max_seq, r)
    m = n // sp
    s_cap, s_rep = starts
    cs.begin_chunk(s_cap, chunk)  # (the capture's chunk)
    c, s = cr._rows(s_cap // r, n)
    (cc, cs_) = calls[0], calls[1]
    for k, call in (("cos", cc), ("sin", cs_)):
        assert isinstance(call[2], IND.Ind) or s_cap == 0, (
            k,
            call[2],
        )  # (start 0 = position 0: a direct 0 is right everywhere)
    for q in range(sp):
        pos = r * (s_cap // r + q * m + torch.arange(m))
        assert torch.equal(c.d[q], host["cos"][pos]) and torch.equal(s.d[q], host["sin"][pos]), (q, r, starts)
    if s_cap == 0:
        return
    # (a replay: the captured calls' arguments as they are, the table rewritten for the replay's chunk)
    cs.begin_chunk(s_rep, chunk)
    for call in (cc, cs_):
        assert run(call) == s_rep != s_cap, (call[2], s_rep)
    for q in range(sp):
        pos = r * (s_rep // r + q * m + torch.arange(m))
        assert torch.equal(cc[1].d[q], host["cos"][pos]) and torch.equal(cs_[1].d[q], host["sin"][pos]), (q, r, starts)
    monkeypatch.setenv("PONE_P_TRACE", "0")  # (off: the direct int, as before)
    calls.clear()
    cr._rows(s_cap // r, n)
    assert all(isinstance(call[2], int) and call[2] == s_cap for call in calls), [c_[2] for c_ in calls]
