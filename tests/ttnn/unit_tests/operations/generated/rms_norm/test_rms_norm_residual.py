# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A residual: x = input + residual.

  * structure: the residual's ring (res_tiles) carries its own pages, xsum (x + residual) the compute dtype; on a
    width-sharded input res_tiles is borrowed from the residual's shard and no kernel binds it through an accessor;
  * values in each regime: resident at C_eff 1, 2 and 4 (and a padded round), streamed with several blocks per row
    (the per-block Σx² partials), width-sharded (the add rides the combine's lookahead); both accumulators;
  * the MX formats with a residual of the same format;
  * one device session: a residual call after a call without one, and before a tt-metal program;
  * a residual of another dtype: float32 beside a bfloat16 or MX input, bfloat16 beside a
    float32 one. res_tiles is in the residual's own dtype and page, the unpacker converts it, and on the 32-bit DEST
    the kernel is built at HiFi2 at most (a mixed-format call, as a weight of another dtype);
  * the residual's read plan: the residual's own reader kernel where it is gated on (structure, and
    values at 1, 2 and 4 residual harts beside C 4), and the add's DEST window / stream depth at several settings.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    memory_config_for,
    mx_pcc,
    pcc as pcc_of,
    reference,
    relative_rms,
)


def _config(fp32, fidelity=None):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity or (ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4),
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


@pytest.fixture
def regime(monkeypatch):
    def set_regime(name, max_k=None, threads=None):
        monkeypatch.setattr(artifacts, "_FORCE_REGIME", name)
        monkeypatch.setattr(artifacts, "_FORCE_NORM_BLOCK_TILES", max_k)
        if threads is not None:
            monkeypatch.setattr(artifacts, "_FORCE_THREAD_PLAN", tuple(threads))

    return set_regime


def _run(
    device, shape, dtype=ttnn.bfloat16, *, fp32=False, placement="DRAM", seed=0, eps=1e-5, res_dtype=None, fidelity=None
):
    torch.manual_seed(seed)
    width = shape[-1]
    res_dtype = res_dtype or dtype
    tx = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
    tr = as_stored(torch.randn(*shape), res_dtype, ttnn.TILE_LAYOUT).float()
    tg = torch.randn(1, 1, 1, width).to(torch.bfloat16)
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    r = ttnn.from_torch(tr, dtype=res_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = rms_norm(x, epsilon=eps, weight=g, residual_input_tensor=r, compute_kernel_config=_config(fp32, fidelity))
    assert out.dtype == dtype and list(out.shape) == list(shape)
    assert out.memory_config() == x.memory_config()
    exact = reference(tx, eps, weight=tg, residual=tr)
    got = ttnn.to_torch(out).double()
    if dtype in ttnn.MX_DTYPES:
        expected = as_stored(exact.float(), dtype, ttnn.TILE_LAYOUT).double()
        pcc = pcc_of(got, expected)
        assert pcc >= mx_pcc(dtype), (dtype, shape, placement, fp32, pcc)
    else:
        rel_rms = relative_rms(got, exact)
        pcc = pcc_of(got, exact)
        assert pcc > 0.9995 and rel_rms < 0.02, f"pcc={pcc:.6f} rel_rms={rel_rms:.5f}"
    return out


# ---------------------------------------------------------------------------
# Structure (host only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("placement", ["DRAM", "width"])
def test_rings(device, placement):
    shape = (1, 1, 64, 1024)
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.mxint8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    r = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.mxint8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    g = ttnn.from_torch(torch.zeros(1, 1, 1, shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, indices = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False)), residual=r
    )
    assert indices == {"x": 0, "weight": 1, "residual": 2, "out": 3}  # the output last
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    assert artifacts.ring_dtype(artifacts.RES_TILES, x) == ttnn.mxint8
    assert artifacts.ring_dtype(artifacts.XSUM, x) == ttnn.bfloat16
    assert artifacts.RES_TILES in rings and artifacts.XSUM in rings
    bound = {b.tensor_parameter_name for kern in spec.kernels for b in kern.tensor_bindings}
    if placement == "width":
        assert rings[artifacts.RES_TILES].borrowed_from == "residual"
        assert bound == {"weight"}
    else:
        assert bound == {"x", "residual", "weight", "out"}


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,placement",
    [
        ((1, 1, 64, 96), "DRAM"),  # tt-metal's MX test shape: one cluster per row
        ((1, 1, 64, 96), "L1"),
        ((1, 1, 64, 96), "width"),  # 3 one-tile slices, 2 rows: the add rides the combine's lookahead
        ((1, 1, 32, 2048), "width"),  # Llama's sharded call
        ((1, 1, 2048, 256), "DRAM"),  # several rows per cluster: C_eff 2
        ((1, 1, 4096, 64), "L1"),  # C_eff 4, two readers
        ((1, 1, 2080, 64), "L1"),  # C_eff 4, a padded last round
        ((1, 1, 50, 128), "DRAM"),  # H not a multiple of 32
    ],
    ids=["dram", "l1", "width", "llama_width", "dram_c2", "l1_c4", "l1_c4_padded", "h_non_aligned"],
)
def test_values(device, shape, placement, fp32):
    _run(device, shape, fp32=fp32, placement=placement)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,max_k,threads",
    [
        ((1, 1, 32, 512), 4, (1, 1, 1)),  # 4 blocks of 4: 4 partials per row
        ((1, 1, 32, 384), 4, (1, 1, 1)),  # Wt 12, k 4: 3 partials
        ((1, 1, 4096, 128), 1, (2, 4, 2)),  # C 4 (128 rows), 4 blocks of 1 per row
        ((1, 1, 64, 256), None, (1, 1, 1)),  # one block per row (k = Wt): one partial, as without a residual
    ],
    ids=["c1_4blocks", "c1_3blocks", "c4_4blocks", "c1_1block"],
)
def test_streamed(device, regime, shape, max_k, threads, fp32):
    regime("streamed", max_k, threads)
    _run(device, shape, fp32=fp32)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_resident_blocks(device, regime, fp32):
    """Resident, several normalize blocks per row: x * gamma reads xsum at block offsets."""
    regime("resident", 8)
    _run(device, (1, 1, 128, 1024), fp32=fp32)


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp4, ttnn.mxint2], ids=["mxint8", "mxfp4", "mxint2"])
@pytest.mark.parametrize("placement", ["DRAM", "width"])
@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_mx(device, dtype, placement, fp32):
    _run(device, (1, 1, 64, 96) if placement == "DRAM" else (1, 1, 32, 1024), dtype, fp32=fp32, placement=placement)


def test_sharded_residual_placement(device, expect_error):
    """A sharded input's residual must be sharded as the input is."""
    shape = (1, 1, 32, 1024)
    config = memory_config_for(device, shape, "width")
    x = ttnn.from_torch(
        torch.randn(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    r = ttnn.from_torch(
        torch.randn(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    g = ttnn.from_torch(torch.randn(1, 1, 1, shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(NotImplementedError, "a sharded input's residual must have the input's memory config"):
        rms_norm(x, epsilon=1e-5, weight=g, residual_input_tensor=r)


def test_one_session(device):
    """A residual call after a call without one, after an MX one, and before a tt-metal program (to_layout)."""
    tx = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, 4, 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(tg, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    rms_norm(x, epsilon=1e-5, weight=g)
    _run(device, (1, 1, 64, 128), seed=1)
    _run(device, (1, 1, 64, 96), ttnn.mxfp8_e4m3, seed=2)
    out = _run(device, (1, 1, 128, 256), placement="L1", seed=3)
    host = ttnn.to_torch(out)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm), host)
    _run(device, (1, 1, 32, 1024), placement="width", seed=4)


# ---------------------------------------------------------------------------
# A residual of another dtype
# ---------------------------------------------------------------------------

OTHER = [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.bfloat16), (ttnn.mxint8, ttnn.float32)]
OTHER_IDS = ["bf16_r32", "f32_r16", "mxint8_r32"]


@pytest.mark.parametrize("dtype,res_dtype", OTHER, ids=OTHER_IDS)
@pytest.mark.parametrize("placement", ["DRAM", "width"])
def test_rings_other_dtype(device, dtype, res_dtype, placement):
    """res_tiles carries the residual's own pages (dtype and entry size); xsum stays in the compute dtype."""
    shape = (1, 1, 64, 1024)
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    r = ttnn.from_torch(
        torch.zeros(shape), dtype=res_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    g = ttnn.from_torch(torch.zeros(1, 1, 1, shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False)), residual=r
    )
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    assert artifacts.ring_dtype(artifacts.RES_TILES, x, residual=r) == res_dtype
    assert artifacts.ring_dtype(artifacts.XSUM, x, residual=r) == artifacts.compute_dtype(x)
    assert artifacts.pages_of(x, residual=r).r == r.buffer_page_size() == ttnn.tile_size(res_dtype)
    if placement == "DRAM":
        assert rings[artifacts.RES_TILES].entry_size == r.buffer_page_size()


def test_fidelity_other_dtype(device):
    """A residual in another unpacked format than the compute dtype is a mixed-format call (HiFi2 at most on the
    32-bit DEST); an MX residual beside an MX input unpacks as bfloat16, like x: single-format, the caller's fidelity.
    """
    HiFi2, HiFi4 = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4

    def t(dtype):
        return ttnn.from_torch(torch.zeros(32, 32), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    x16, x32, xmx = t(ttnn.bfloat16), t(ttnn.float32), t(ttnn.mxint8)
    cfg = artifacts.resolve_compute_config(_config(True, HiFi4))
    assert artifacts.kernel_fidelity(x16, x16, cfg, t(ttnn.float32)) == HiFi2
    assert artifacts.kernel_fidelity(x32, x32, cfg, t(ttnn.bfloat16)) == HiFi2
    assert artifacts.kernel_fidelity(xmx, x16, cfg, t(ttnn.float32)) == HiFi2
    assert artifacts.kernel_fidelity(xmx, x16, cfg, t(ttnn.mxint8)) == HiFi4
    assert artifacts.kernel_fidelity(x16, x16, cfg, t(ttnn.bfloat16)) == HiFi4
    assert artifacts.kernel_fidelity(x16, x16, artifacts.resolve_compute_config(_config(False)), x32) == HiFi4


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("dtype,res_dtype", OTHER, ids=OTHER_IDS)
@pytest.mark.parametrize(
    "shape,placement",
    [
        ((1, 1, 2048, 256), "DRAM"),  # resident, several rows per cluster
        ((1, 1, 32, 2048), "DRAM"),  # one tile-row: W split across cores
        ((1, 1, 64, 1024), "width"),
        ((1, 1, 64, 1024), "block"),
    ],
    ids=["resident", "split", "width", "block"],
)
def test_values_other_dtype(device, shape, placement, dtype, res_dtype, fp32):
    _run(device, shape, dtype, fp32=fp32, placement=placement, res_dtype=res_dtype)


@pytest.mark.parametrize("dtype,res_dtype", OTHER, ids=OTHER_IDS)
def test_streamed_other_dtype(device, regime, dtype, res_dtype):
    """Streamed: the sum is recomputed per block in both passes, so the residual ring is read twice per row."""
    regime("streamed", 4, (1, 1, 1))
    _run(device, (1, 1, 32, 512), dtype, fp32=True, res_dtype=res_dtype)


@pytest.mark.parametrize("dtype,res_dtype", OTHER, ids=OTHER_IDS)
def test_hifi4_dest32_other_dtype(device, dtype, res_dtype):
    """tt-metal's unit-test config (HiFi4, the 32-bit DEST) with a residual of another dtype: built at HiFi2."""
    _run(device, (1, 1, 64, 256), dtype, fp32=True, res_dtype=res_dtype, fidelity=ttnn.MathFidelity.HiFi4)


def test_one_session_other_dtype(device):
    """A residual of another dtype after one of the same dtype, and before a tt-metal program (to_layout)."""
    _run(device, (1, 1, 64, 128), seed=1)
    out = _run(device, (1, 1, 64, 256), ttnn.bfloat16, placement="L1", seed=2, res_dtype=ttnn.float32)
    host = ttnn.to_torch(out)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm), host)


# ---------------------------------------------------------------------------
# The residual path's read plan (the residual's own reader) and the add's DEST window / stream depth
# ---------------------------------------------------------------------------


def _spec_for(device, shape, placement):
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    r = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    blocking = artifacts.select_blocking(x, None, out, residual=r)
    spec, _, _ = artifacts.create_program_artifacts(
        x, None, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False)), residual=r
    )
    return blocking, {kern.unique_id: kern for kern in spec.kernels}, {d.unique_id: d for d in spec.dataflow_buffers}


@pytest.mark.parametrize(
    "shape,placement,separate",
    [
        ((1, 1, 64, 256), "DRAM", True),  # 2 clusters of 32: the reads' issue binds
        ((1, 1, 64, 256), "L1", True),  # compute-bound plan
        ((1, 1, 1024, 256), "DRAM", False),  # the whole grid on the 2 channels: the x reader reads both
        ((1, 1, 32, 4022), "L1", True),  # split
        ((1, 1, 64, 256), "width", False),  # a borrowed shard: no reads
    ],
    ids=["dram_few", "l1", "dram_full_grid", "split_l1", "width"],
)
def test_res_reader_structure(device, shape, placement, separate):
    blocking, kernels, rings = _spec_for(device, shape, placement)
    assert ("res_reader" in kernels) == separate
    reader_tensors = {b.tensor_parameter_name for b in kernels["reader"].tensor_bindings}
    if separate:
        assert {b.tensor_parameter_name for b in kernels["res_reader"].tensor_bindings} == {"residual"}
        assert reader_tensors == {"x"}
        harts = (
            blocking.reader_threads
            + blocking.writer_threads
            + artifacts.WEIGHT_READER_THREADS
            + kernels["res_reader"].num_threads
            + (artifacts.COMBINE_THREADS if "combine" in kernels else 0)
        )
        assert harts <= artifacts.FREE_DM_HARTS
        assert blocking.compute_threads % kernels["res_reader"].num_threads == 0
    elif placement != "width":
        assert reader_tensors == {"x", "residual"}
    if blocking.regime == "resident":
        # the two stream rings hold RES_STREAM_DEPTH_WINDOWS add windows per NEO, whatever k is
        depth = artifacts.res_stream_tiles() * blocking.compute_threads
        assert rings[artifacts.X_TILES].num_entries == rings[artifacts.RES_TILES].num_entries == depth
        assert rings[artifacts.XSUM].num_entries == blocking.Wt * artifacts.X_ROWS_IN_FLIGHT * blocking.compute_threads


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,placement,threads,res_readers,expected",
    [
        ((1, 1, 4096, 64), "L1", (1, 4, 1), 2, 2),  # two residual harts, each feeding two NEOs
        ((1, 1, 4096, 64), "L1", (1, 4, 1), 4, 2),  # 4 asked: 3 harts free, clamped to a divisor of C
        ((1, 1, 2080, 96), "L1", None, 1, 1),  # the plan (2, 4, 2) and one residual hart; a padded round, Wt 3
        ((1, 1, 64, 160), "DRAM", None, 1, 1),  # Wt 5: a short last add window
    ],
    ids=["rr2_c4", "rr4_clamped_c4", "rr1_plan_padded", "rr1_short_window"],
)
def test_res_reader_values(device, monkeypatch, regime, shape, placement, threads, res_readers, expected, fp32):
    monkeypatch.setattr(artifacts, "RES_READER_THREADS", res_readers)
    if threads is not None:
        regime(None, threads=threads)
    x = ttnn.from_torch(
        torch.zeros(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config_for(device, shape, placement),
    )
    blocking = artifacts.select_blocking(x, None, ttnn.allocate_tensor_on_device(x.spec, device), residual=x)
    assert artifacts.res_reader_threads(blocking, x, x) == expected
    _run(device, shape, fp32=fp32, placement=placement)


@pytest.mark.parametrize(
    "windows,window", [(0, 4), (1, 1), (2, 2), (1, 8)], ids=["depth_in_blocks", "w1", "w2x2", "w8"]
)
def test_add_window_values(device, monkeypatch, windows, window):
    """The add's DEST window and the stream depth are free knobs: every setting gives the same result."""
    monkeypatch.setattr(artifacts, "RES_STREAM_DEPTH_WINDOWS", windows)
    monkeypatch.setattr(artifacts, "RES_ADD_DEST_BLOCK_TILES", window)
    _run(device, (1, 1, 128, 352), placement="DRAM")  # Wt 11: windows that do not divide the row
