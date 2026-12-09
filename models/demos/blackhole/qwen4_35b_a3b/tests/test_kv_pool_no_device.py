# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the raw fp8_e4m3 KV pool's tensor helpers (``kv_pool``) and the wiring of every create / zero / reset / width site (P2 F1 M1; b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s2 / s3).  No device: a byte-level fake of the few
ttnn calls the helpers make (``empty`` / ``from_torch`` to FP8 / ``slice_write`` / ``to_torch`` through a mesh composer), which REFUSES what the real ops refuse for FP8 (``zeros`` / ``full`` / ``fill`` / ``zeros_like``, a
single-device ``to_torch``).

* create: every row zero except the K-split ones columns (0x38), the dummy-key row zero too; blocks of <= 4096 rows; the plain pool is all-zero bytes;
* zero: a pool poisoned with 0xA5 reads all 0x00 afterwards (the partial last block, the flat view of a [1, U, ctx, C] slab, the zero page and the dummy row included);
* row writes by runs, duplicates / out-of-range refused, the NaN codes 0x7F / 0xFF never written;
* the readiness gate: an e4m3 chain / prefill is refused until its writers exist;
* the sites: no width derived from a bf16 constant (``kv_cols - head_dim``, ``kv_cols - 2 head_dim``, ``ksp.K_COL`` as the pool's K column), ``ConverterLayer.reset`` has no dtype literal and zeroes an FP8 pool by blocks in BOTH reset modes,
  ``reset_fast.zero_`` takes the FP8 route, ``strip_ones`` refuses unknown widths and knows 576;
* every helper MUTANT must be caught.
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``).
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build, reset_fast

TTNN = Path(kv_pool.__file__).parent
FP8 = ttnn.DataType.FP8_E4M3
_VALS = kq.dequant_codes(np.arange(256, dtype=np.uint8)).astype(np.float32)
LUT = {
    np.float32(_VALS[c]).view(np.uint32).item(): c for c in range(255, -1, -1)
}  # several codes decode to one value (the flushed subnormals): the LOWEST code is the one the pool stores (0x00 / 0x80 for zero)


class FT:
    """A fake FP8 / bf16 device tensor backed by bytes (FP8) or nothing (bf16)."""

    def __init__(self, shape, dtype=FP8, data=None, name="t"):
        self.shape, self.dtype, self.layout, self.name = tuple(shape), dtype, "RM", name
        self.data = np.full(shape, 0xA5, np.uint8) if data is None and dtype == FP8 else data  # fresh allocation = junk

    def device(self):
        return "mesh"

    def memory_config(self):
        return "DRAM"


@pytest.fixture
def fake(monkeypatch):
    log = []

    def empty(shape, dtype=None, layout=None, device=None, memory_config=None):
        assert dtype == FP8 and device == "mesh"
        log.append(("empty", tuple(shape)))
        return FT(shape)

    def from_torch(t, dtype=None, layout=None, device=None, memory_config=None, **k):
        assert dtype == FP8 and t.dtype == torch.float32 and tuple(t.shape)[:2] == (1, 1)
        log.append(("from_torch", tuple(t.shape)))
        bits = t.contiguous().view(torch.int32).numpy().astype(np.uint32)
        return FT(t.shape, FP8, np.vectorize(LUT.__getitem__, otypes=[np.uint8])(bits).reshape(t.shape))

    def slice_write(src, dst, begin, end, step):
        assert (
            step == [1, 1, 1, 1]
            and begin[0] == begin[1] == 0
            and end[3] == dst.shape[3] == src.shape[3]
            and src.shape[2] == end[2] - begin[2]
        )
        log.append(("slice_write", begin[2], end[2]))
        dst.data[0, 0, begin[2] : end[2]] = src.data[0, 0]

    def view(t, shape):
        assert int(np.prod(shape)) == int(np.prod(t.shape))
        log.append(("view", tuple(shape)))
        return FT(shape, t.dtype, t.data.reshape(shape))

    def to_torch(t, mesh_composer=None):
        assert mesh_composer is not None, "single-device to_torch refuses FP8"
        return torch.from_numpy(t.data.copy()).view(torch.float8_e4m3fn)

    def refuse(name):
        def f(*a, **k):
            raise RuntimeError(f"{name} refuses FP8")

        return f

    def sl(t, begin, end, **k):
        s = tuple(slice(b, e) for b, e in zip(begin, end))
        return FT([e - b for b, e in zip(begin, end)], t.dtype, t.data[s].copy())

    monkeypatch.setattr(ttnn, "empty", empty)
    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    monkeypatch.setattr(ttnn.experimental, "slice_write", slice_write)
    monkeypatch.setattr(ttnn.experimental, "view", view)
    monkeypatch.setattr(ttnn, "to_torch", to_torch)
    monkeypatch.setattr(ttnn, "slice", sl)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: log.append(("dealloc",)))
    monkeypatch.setattr(ttnn, "ConcatMeshToTensor", lambda dev, dim=0: ("composer", dev, dim))
    for n in ("zeros", "full", "fill", "zeros_like"):
        monkeypatch.setattr(ttnn, n, refuse(n))
    return log


def refs(layout, rows, zero_rows=()):
    want = np.zeros((rows, layout.row_cols), np.uint8)
    if layout.ksplit:
        want[:, layout.head_dim : layout.k_col] = kl.ONES_BYTE
    want[list(zero_rows)] = 0
    return want


@pytest.mark.parametrize("ksplit", [True, False])
def test_create_is_zero_but_the_ones_columns_and_the_dummy_row_is_all_zero(fake, ksplit):
    L = kl.KvLayout("e4m3", ksplit)
    rows = 2 * kv_pool.BLK + 777  # a partial last block
    pool = kv_pool.create("mesh", L, rows, zero_rows=[rows - 1, 5])
    assert pool.shape == (1, 1, rows, L.row_cols) and np.array_equal(pool.data[0, 0], refs(L, rows, [rows - 1, 5]))
    assert not (pool.data == 0xA5).any()  # every junk byte of the fresh allocation was overwritten
    sizes = [e[2] - e[1] for e in fake if e[0] == "slice_write"]
    assert (
        max(sizes) <= kv_pool.BLK and sum(sizes[:3]) == rows and sizes[3:] == [1, 1]
    )  # three blocks, then one row per zero row
    assert not any(e[0] == "from_torch" and e[1][2] > kv_pool.BLK for e in fake)  # no host image bigger than a block


def test_zero_clears_a_poisoned_pool_including_the_partial_tail_and_the_flat_view_of_a_slab(fake):
    for shape in ((1, 1, 2 * kv_pool.BLK + 5, 576), (1, 3, 2000, 576), (1, 1, 7, 512)):
        pool = FT(shape, name="poisoned")
        assert kv_pool.zero_(pool) == "fp8_blocks" and not pool.data.any(), shape


def test_write_row_ids_goes_out_by_runs_and_refuses_duplicates_and_out_of_range(fake, expect_error):
    L = kl.KvLayout("e4m3", True)
    pool = kv_pool.create("mesh", L, 300)
    rows = np.array([5, 6, 7, 100, 101, 250])
    rng = np.random.default_rng(0)
    codes = (
        rng.integers(8, 0x7E, size=(len(rows), L.row_cols)) | (rng.integers(0, 2, size=(len(rows), L.row_cols)) << 7)
    ).astype(
        np.uint8
    )  # normal codes: the subnormals decode to zero
    fake.clear()
    kv_pool.write_row_ids("mesh", pool, rows, codes)
    assert [(e[1], e[2]) for e in fake if e[0] == "slice_write"] == [(5, 8), (100, 102), (250, 251)]
    want = refs(L, 300)
    want[rows] = codes
    assert np.array_equal(pool.data[0, 0], want)
    with expect_error(ValueError, "duplicate"):
        kv_pool.write_row_ids("mesh", pool, np.array([3, 3]), codes[:2])
    with expect_error(ValueError, "outside the pool"):
        kv_pool.write_rows("mesh", pool, 299, codes[:2])
    with expect_error(ValueError, "outside the pool"):
        kv_pool.write_rows("mesh", pool, 0, codes[:2, :512])


def test_the_nan_codes_are_never_written(fake, expect_error):
    pool = kv_pool.create("mesh", kl.KvLayout("e4m3", False), 8)
    for bad in (0x7F, 0xFF):
        with expect_error(ValueError, "0x7F"):
            kv_pool.write_rows("mesh", pool, 0, np.full((1, 512), bad, np.uint8))
    assert not (pool.data & 0x7F == 0x7F).any()


def test_read_bytes_goes_through_a_mesh_composer(fake):
    pool = kv_pool.create("mesh", kl.KvLayout("e4m3", True), 16, zero_rows=[3])
    got = kv_pool.read_bytes("mesh", ttnn.slice(pool, (0, 0, 2, 0), (1, 1, 5, 576)))
    assert (
        got.dtype == np.uint8
        and np.array_equal(got.reshape(3, 576), pool.data[0, 0, 2:5])
        and not got.reshape(3, 576)[1].any()
    )


def test_the_pool_helpers_never_call_an_op_that_refuses_fp8(fake):
    pool = kv_pool.create("mesh", kl.KvLayout("e4m3", True), 5000, zero_rows=[1])
    kv_pool.zero_(pool)  # the fixture raises for zeros / full / fill / zeros_like and for a composer-less to_torch
    assert kv_pool.is_fp8(pool) and not kv_pool.is_fp8(FT((1, 1, 8, 8), dtype="bf16", data=None))


def test_the_readiness_gate_is_open_on_both_sides_and_each_side_closes_alone(monkeypatch, expect_error):
    e, b = kl.KvLayout("e4m3", True), kl.KvLayout("bf16", True)
    kv_pool.check_ready(b)
    kv_pool.check_ready(b, "prefill")  # bf16: always
    assert kv_pool.READY == {
        "decode": True,
        "prefill": True,
    }  # W1 (P2 M2) and W2 (QsaPrefill._kv_write_w2; history reads go through the rows path)
    kv_pool.check_ready(e)
    kv_pool.check_ready(e, "prefill")
    monkeypatch.setitem(
        kv_pool.READY, "prefill", False
    )  # the sides are independent: closing prefill refuses prefill and nothing else
    with expect_error(NotImplementedError, "prefill"):
        kv_pool.check_ready(e, "prefill")
    kv_pool.check_ready(e)
    monkeypatch.setitem(kv_pool.READY, "decode", False)
    with expect_error(NotImplementedError, "decode"):
        kv_pool.check_ready(e)


def test_qsa_flag_parses_the_format_once_and_refuses_anything_else(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag

    monkeypatch.delenv(qsa_flag.ENV_KV_FMT, raising=False)
    assert (
        qsa_flag.kv_fmt() == "bf16" and "kv_fmt" not in qsa_flag.chain_options()
    )  # default: the chain options are today's
    monkeypatch.setenv(qsa_flag.ENV_KV_FMT, "e4m3")
    assert qsa_flag.kv_fmt() == "e4m3" and qsa_flag.chain_options()["kv_fmt"] == "e4m3"
    for bad in ("fp8", "bfp8_b", "E4M3", ""):
        monkeypatch.setenv(qsa_flag.ENV_KV_FMT, bad)
        with expect_error(ValueError):
            qsa_flag.kv_fmt()


# ----------------------------------------------------------------------------------------------------------------------- the sites
def src(name):
    return (TTNN / name).read_text()


def body(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0]


def test_no_site_derives_the_pool_geometry_from_a_bf16_constant():
    prefill, stock = src("qsa_prefill.py"), src("qsa_stock.py")
    for bad in ("self.kv_cols - hd", "self.kv_cols - 2 * s.head_dim", "kv_cols - 2 * "):
        assert (
            bad not in prefill
        ), bad  # K at kv_cols - hd = column 320 at 576 (K[32:256] + the pad); kv_cols - 2 hd = 64 ones columns at 576
    assert "self.layout.k_col" in prefill and "self.layout.ones_cols" in prefill
    for bad in ("ksp.K_COL", "ksp.KV_WIDTH", "= 2 * s.head_dim\n"):
        assert bad not in stock, bad
    assert "self.layout.k_col" in stock and "self.layout.row_cols" in stock and "self.layout.q_cols" in stock
    assert "q_cols=self.q_cols" in stock  # the sparse query of an e4m3 chain is as wide as its pool row
    assert (
        "needs the fused chain with kv_mode 'row'" in stock and "kv_pool.check_ready(self.layout" in stock
    )  # e4m3: only the fused row chain, and only once its writers exist
    assert "q_cols or ksp.KV_WIDTH" in src("fused/qsa_q4/__init__.py")


def test_the_layer_reset_has_no_dtype_literal_and_zeroes_an_fp8_pool_by_blocks_in_both_modes(fake, monkeypatch):
    text = body(src("model_build.py"), "    def reset(self):", "def _rope_tables")
    assert "ttnn.bfloat16" not in text and "kv_pool.zero_" in text
    pool = FT((1, 1, 5000, 576), name="pool")
    bf = lambda n: SimpleNamespace(
        dtype=ttnn.bfloat16, shape=(1, 2, 8, 4), layout="TILE", name=n, memory_config=lambda: "DRAM"
    )  # noqa: E731
    calls = []
    fake_from_torch = ttnn.from_torch  # the byte-level fake of the fixture
    for mode in ("device", "host"):
        monkeypatch.setenv(reset_fast.ENV, mode)
        pool.data[:] = 0xA5
        layer = object.__new__(model_build.ConverterLayer)
        layer.kind, layer.mix = "qsa", SimpleNamespace(chain=SimpleNamespace(kv=pool, idx=bf("idx"), ring=bf("ring")))
        monkeypatch.setattr(
            reset_fast,
            "zero_",
            lambda t, calls=calls: (calls.append(t.name), "fill")[1] if not kv_pool.is_fp8(t) else kv_pool.zero_(t),
        )

        def from_torch(t, **k):
            if k.get("dtype") != FP8:
                return "host"
            assert t.shape[2] <= kv_pool.BLK, "a host zero tensor of the FP8 pool"
            return fake_from_torch(t, **k)

        monkeypatch.setattr(ttnn, "from_torch", from_torch)
        monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda h, d: calls.append(("h2d", d.name)))
        layer.reset()
        assert not pool.data.any(), mode
    assert (
        ("h2d", "idx") in calls and ("h2d", "ring") in calls and "idx" in calls and "ring" in calls
    )  # the bf16 tensors keep their old per-mode routes


def test_reset_fast_zero_takes_the_fp8_route_not_fill_or_zeros_like(fake):
    pool = FT((1, 1, 300, 576))
    stats = dict(reset_fast.STATS)
    assert reset_fast.zero_(pool) == "fp8_blocks" and not pool.data.any()
    assert (
        reset_fast.STATS.get("fp8_blocks", 0) == stats.get("fp8_blocks", 0) + 1
        and reset_fast.STATS["fill"] == stats["fill"]
    )


def test_strip_ones_knows_the_576_row_and_refuses_unknown_pool_like_widths(expect_error):
    x544, x576 = torch.randn(2, 3, 544), torch.randn(2, 3, 576)
    for x in (x544, x576):
        y = ksp.strip_ones(x)
        assert (
            y.shape == (2, 3, 512)
            and torch.equal(y[..., :256], x[..., :256])
            and torch.equal(y[..., 256:], x[..., 288:544])
        )
    z = torch.randn(2, 3, 512)
    assert ksp.strip_ones(z) is z
    for w in (513, 520, 640, 1088):
        with expect_error(ValueError, "neither"):
            ksp.strip_ones(torch.randn(1, w))  # a pool-row-like width of an unknown layout
    for w in (8, 288, 511):
        t = torch.randn(1, w)
        assert ksp.strip_ones(t) is t  # narrower than any pool row: a toy tensor, unchanged


def test_query_rows_widths(expect_error):
    ks = ksp.KSplit(4, 8)
    qn = torch.randn(8, 256)
    a, b = ksp.query_rows(qn, ks), ksp.query_rows(qn, ks, 576)
    assert a.shape == (ks.rows, 544) and b.shape == (ks.rows, 576)
    assert (
        torch.equal(a[:, 288:], b[:, 288:544]) and not b[:, :288].any() and not b[:, 544:].any()
    )  # q at column 288, zeros before and (576) after
    with expect_error(ValueError):
        ksp.query_rows(qn, ks, 512)


def test_state_spec_counts_the_fp8_pool_at_one_byte_per_element():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.state import Buf

    assert (
        Buf("kv", (1, 1, 128, 512), "e4m3", "rm").bytes == 128 * 512
        and Buf("kv", (1, 1, 128, 512), "bf16", "rm").bytes == 128 * 1024
    )


# ----------------------------------------------------------------------------------------------------------------------- mutants
MUTANTS = {
    "create_skips_the_last_block": (
        "    for r0 in range(0, rows, BLK):\n        write_rows(dev, pool, r0, base[: min(BLK, rows - r0)])",
        "    for r0 in range(0, rows - BLK, BLK):\n        write_rows(dev, pool, r0, base[: min(BLK, rows - r0)])",
    ),
    "create_without_the_ones": ("        base[:, layout.head_dim : layout.k_col] = kl.ONES_BYTE\n", "        pass\n"),
    "create_ones_byte_wrong": ("= kl.ONES_BYTE\n    for r0", "= 0x3F\n    for r0"),
    "create_dummy_row_keeps_the_ones": (
        "    for z in zero_rows:\n        write_rows(dev, pool, int(z), np.zeros((1, cols), np.uint8))\n",
        "",
    ),
    "zero_misses_the_tail": (
        "    for r0 in range(0, rows, BLK):\n        n = min(BLK, rows - r0)\n        write_rows(dev, flat, r0, zeros[:n])",
        "    for r0 in range(0, rows - BLK + 1, BLK):\n        n = min(BLK, rows - r0)\n        write_rows(dev, flat, r0, zeros[:n])",
    ),
    "zero_ignores_the_batch_dim": (
        "        if shape[0] == 1 and shape[1] == 1\n        else ttnn.experimental.view(pool, (1, 1, shape[0] * shape[1] * shape[2], shape[3]))\n    )",
        "        if True\n        else None\n    )",
    ),
    "write_rows_unchecked": (
        "    if not (0 <= r0 and r0 + n <= pool.shape[2] and cols == pool.shape[3]):\n        raise",
        "    if False:\n        raise",
    ),
    "runs_not_split": ("        if i == len(rows) or rows[i] != rows[i - 1] + 1:", "        if i == len(rows):"),
    "duplicates_allowed": (
        "    if len(set(rows.tolist())) != len(rows):\n        raise",
        "    if False:\n        raise",
    ),
    "nan_codes_allowed": ("    if ((codes & 0x7F) == 0x7F).any():\n        raise", "    if False:\n        raise"),
    "read_without_composer": (
        "    host = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))",
        "    host = ttnn.to_torch(t)",
    ),
    "ready_always": ('    if layout.fmt != "e4m3" or READY[what]:', "    if True:"),
    "ready_sides_shared": ("or READY[what]:", 'or READY["decode"]:'),
    "is_fp8_never": ("    return t.dtype == ttnn.DataType.FP8_E4M3", "    return False"),
}


def _load_mutant(name):
    import importlib.util
    import sys

    text = (TTNN / "kv_pool.py").read_text()
    old, new = MUTANTS[name]
    assert text.count(old) == 1, name
    spec = importlib.util.spec_from_loader(f"kv_pool_mut_{name}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(text.replace(old, new), f"<{name}>", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_pool_helper_mutant_is_caught(name, fake, monkeypatch, expect_error):
    """the helper module is swapped for the mutated copy (in this file and in the sites that import it) while the behavioural tests above run; one failing test = killed"""
    global kv_pool
    real, mut = kv_pool, _load_mutant(name)
    names = [
        n
        for n, fn in globals().items()
        if n.startswith("test_")
        and n
        not in (
            "test_every_pool_helper_mutant_is_caught",
            "test_the_layer_reset_has_no_dtype_literal_and_zeroes_an_fp8_pool_by_blocks_in_both_modes",
            "test_reset_fast_zero_takes_the_fp8_route_not_fill_or_zeros_like",
            "test_no_site_derives_the_pool_geometry_from_a_bf16_constant",
            "test_qsa_flag_parses_the_format_once_and_refuses_anything_else",
        )
        and not hasattr(fn, "pytestmark")
    ]
    killed = False
    try:
        kv_pool = mut
        for n in names:
            fn = globals()[n]
            args = {
                p: {"fake": fake, "monkeypatch": monkeypatch, "expect_error": expect_error}[p]
                for p in fn.__code__.co_varnames[: fn.__code__.co_argcount]
            }
            try:
                fn(**args)
            except (Exception, pytest.fail.Exception):  # noqa: BLE001
                killed = True
                break
        if not killed:  # the parametrised create test, one case
            try:
                (
                    test_create_is_zero_but_the_ones_columns_and_the_dummy_row_is_all_zero.__wrapped__(fake, True)
                    if hasattr(test_create_is_zero_but_the_ones_columns_and_the_dummy_row_is_all_zero, "__wrapped__")
                    else _create_case(fake, True)
                )
            except (Exception, pytest.fail.Exception):  # noqa: BLE001
                killed = True
    finally:
        kv_pool = real
    assert killed, f"mutant {name} survived"


def _create_case(fake, ksplit):
    L = kl.KvLayout("e4m3", ksplit)
    rows = 2 * kv_pool.BLK + 777
    pool = kv_pool.create("mesh", L, rows, zero_rows=[rows - 1, 5])
    assert np.array_equal(pool.data[0, 0], refs(L, rows, [rows - 1, 5]))
