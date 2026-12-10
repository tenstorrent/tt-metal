# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The width-split-combine regime of rms_norm: an interleaved input of few wide tile-rows (the models'
one-tile-row calls) is cut into column slices, G cores per tile-row, and the slices' partial Σx² are combined with
the sharded-width mechanism (one combine group per tile-row).

  * structure: clusters engaged on (1,1,32,2048) go from 1 (rows path) to G; each core's slice is read and
    written through the tensors' accessors (a logical shard: no borrowed ring), the combine kernel runs on every
    engaged core; the selection by width, group size and bound;
  * values: one group and several (multicast rectangles across grid rows, padded per group), an odd group, both
    gather forms, DRAM and L1, both DEST widths, H non-aligned, a residual, a tile-layout weight (both reads), MX;
  * called twice on different inputs (every core, semaphore and ring ran and was reset);
  * one device session: after a tt-metal program, before a tt-metal program.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    assert_close,
    mx_pcc,
    pcc as pcc_of,
    reference,
)

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _inputs(device, shape, *, seed=0, memory=DRAM, tile_weight=False, dtype=ttnn.bfloat16):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, -(-shape[-1] // 32), 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory)
    if tile_weight:
        g = ttnn.from_torch(
            tg.reshape(1, 1, 1, -1)[..., : shape[-1]],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=DRAM,
        )
    else:
        g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
    return tx, tg, x, g


def _blocking(device, shape, memory=DRAM):
    _, _, x, g = _inputs(device, shape, memory=memory)
    return artifacts.select_blocking(x, g, ttnn.allocate_tensor_on_device(x.spec, device))


def _run(device, shape, *, eps=1e-5, fp32=False, seed=0, memory=DRAM, expect_split=True, **kwargs):
    tx, tg, x, g = _inputs(device, shape, seed=seed, memory=memory, **kwargs)
    if expect_split:
        assert artifacts.select_blocking(x, g, ttnn.allocate_tensor_on_device(x.spec, device)).regime == "split"
    out = rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32))
    assert out.memory_config() == x.memory_config()  # where the input is, interleaved
    assert_close(ttnn.to_torch(out), reference(tx, eps, weight=tg))
    return out


@pytest.fixture
def max_group(monkeypatch):
    def set_max(n):
        monkeypatch.setattr(artifacts, "WIDTH_SPLIT_MAX_GROUP", n)
        monkeypatch.setattr(artifacts, "WIDTH_SPLIT_WIDE_MAX_GROUP", n)  # a cap on G, wide slices too

    return set_max


# ---------------------------------------------------------------------------
# Structure and selection
# ---------------------------------------------------------------------------


def test_clusters_engaged(device, monkeypatch):
    """Llama's interleaved call: one NEO of one cluster on the rows path, G clusters split (G > 1)."""
    shape = (1, 1, 32, 2048)
    _, _, x, g = _inputs(device, shape)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    config = artifacts.resolve_compute_config(_config(False))
    split = artifacts.select_blocking(x, g, out)
    monkeypatch.setattr(artifacts, "_FORCE_REGIME", "resident")
    rows = artifacts.select_blocking(x, g, out)
    monkeypatch.setattr(artifacts, "_FORCE_REGIME", None)
    assert len(rows.counts) == 1 and rows.compute_threads == 1
    G = len(split.group)
    assert split.regime == "split" and G > 1 and len(split.groups) == 1 and split.Wt * G == 64
    assert len(split.counts) == G and split.core_set.num_cores() == G

    spec, run_args, _ = artifacts.create_program_artifacts(x, g, out, epsilon=1e-5, config=config)
    threads = {k.unique_id: k.num_threads for k in spec.kernels}
    assert threads == {"reader": 1, "weight_reader": 1, "compute": 1, "writer": 1, "combine": 1}
    assert all(wu.target_nodes.num_cores() == G for wu in spec.work_units)
    # A logical shard: the slice is read and written through the accessors; no ring is borrowed from a tensor.
    bound = {b.tensor_parameter_name for kern in spec.kernels for b in kern.tensor_bindings}
    assert bound == {"x", "weight", "out"}
    # The row's rinv tile is the last entry of its gather slot; no rinv ring on a combine regime.
    rings = {d.unique_id for d in spec.dataflow_buffers}
    assert rings >= {"x_tiles", "out_tiles", "gather"} and "rinv" not in rings


def test_selection(device, max_group):
    """Width, group size and bound: narrow rows and DRAM-saturating row counts stay on the rows path."""

    def regime(shape, memory=DRAM):
        b = _blocking(device, shape, memory)
        return b.regime, len(b.group) if b.regime == "split" else 1, len(b.groups)

    assert regime((1, 1, 32, 384)) == ("resident", 1, 0)  # 12 tiles < WIDTH_SPLIT_MIN_ROW_TILES
    assert regime((1, 1, 32, 512)) == ("split", 16, 1)  # 16 tiles: WIDTH_SPLIT_MIN_ROW_TILES
    assert regime((1, 1, 128, 512)) == ("split", 8, 4)
    assert regime((1, 1, 512, 512)) == ("resident", 1, 0)  # DRAM, G 2 < WIDTH_SPLIT_MIN_GROUP["dram"]
    assert regime((1, 1, 512, 512), L1) == ("split", 2, 16)
    assert regime((1, 1, 32, 2048)) == ("split", 16, 1)  # WIDTH_SPLIT_MAX_GROUP
    assert regime((1, 1, 32, 2560)) == ("split", 16, 1)  # 80 tiles: 16 slices of 5
    assert regime((1, 1, 128, 4096)) == ("split", 8, 4)  # 4 rows: 32 // 4 cores a row
    assert regime((1, 1, 256, 1024)) == ("split", 4, 8)
    assert regime((1, 1, 512, 1024)) == ("resident", 1, 0)  # DRAM, G 2 < WIDTH_SPLIT_MIN_GROUP["dram"]
    assert regime((1, 1, 512, 1024), L1) == ("split", 2, 16)  # from L1 G 2 pays
    assert regime((1, 1, 1056, 1024), L1) == ("resident", 1, 0)  # 33 rows: more rows than cores
    # A slice wider than WIDTH_SPLIT_WIDE_SLICE_TILES at G 16 lets G grow to 32; in DRAM only while
    # that slice is within WIDTH_SPLIT_WIDE_MAX_SLICE_BYTES (a bfloat16 slice of 16 tiles is, a float32 one is not).
    assert regime((1, 1, 32, 8192)) == ("split", 32, 1)  # 16 bfloat16 tiles (32 KiB) at G 16
    assert regime((1, 1, 32, 8192), L1) == ("split", 32, 1)
    assert regime((1, 1, 32, 4096), L1) == ("split", 16, 1)  # 8 tiles at G 16: not wider than 8
    max_group(32)
    assert regime((1, 1, 32, 2560)) == ("split", 20, 1)


def test_selection_float32(device):
    """The selection for a float32 input (host only): a float32 slice of 16 tiles is 64 KiB, so in DRAM G stays
    16 and from L1 it grows to 32; a float32 row of 256 tiles does not fit resident, so in DRAM the split takes it
    from G 2 (the rows path would read x twice)."""

    def regime(shape, memory=DRAM):
        tx = torch.randn(*shape, dtype=torch.bfloat16).float()
        x = ttnn.from_torch(tx, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory)
        g = ttnn.from_torch(
            torch.randn(1, 1, shape[-1] // 32, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=DRAM,
        )
        b = artifacts.select_blocking(x, g, ttnn.allocate_tensor_on_device(x.spec, device))
        return b.regime, len(b.group) if b.regime == "split" else 1, len(b.groups)

    assert regime((1, 1, 32, 8192)) == ("split", 16, 1)  # 64 KiB a core at G 16: the bytes bind
    assert regime((1, 1, 32, 8192), L1) == ("split", 32, 1)
    assert regime((1, 1, 128, 4096), L1) == ("split", 8, 4)  # 32 // 4 cores a row
    assert regime((1, 1, 288, 8192)) == ("split", 2, 9)  # rows path streamed: G 2 < 4 still pays
    assert regime((1, 1, 512, 1024)) == ("resident", 1, 0)  # a resident row: G 2 still loses in DRAM


def test_multicast_rects(device, max_group):
    """Every group's rectangles cover exactly its cores, padded to one count, the combiner's own range one short."""
    max_group(10)
    b = _blocking(device, (1, 1, 96, 2560), L1)  # 3 rows of 80 tiles: G 10, groups straddle rows
    assert b.regime == "split" and len(b.groups) == 3 and len(b.group) == 10
    rects, n = artifacts.multicast_rects(device, b)
    assert len(rects) == 3 * n and n == 2
    for g, group in enumerate(b.groups):
        assert sum(r[4] for r in rects[g * n : (g + 1) * n]) == len(group) - 1


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,memory,group",
    [
        ((1, 1, 32, 2048), DRAM, None),  # Llama: one group of 16, 4 tiles a core
        ((1, 1, 32, 2048), L1, 32),  # one group of 32: the 1 x G-free pairwise sum on the full grid
        ((1, 1, 32, 2560), DRAM, None),  # Qwen: 16 slices of 5 tiles
        ((1, 1, 32, 8192), DRAM, None),  # 16 tiles a core
        ((1, 1, 128, 4096), DRAM, None),  # 4 groups of 8
        ((1, 1, 96, 2560), L1, 10),  # 3 groups of 10, each straddling grid rows (2 rectangles)
        ((1, 1, 32, 1792), DRAM, 7),  # an odd group from PAIRWISE_GATHER_MIN_GROUP: the zero pad tile
        ((1, 1, 32, 2560), DRAM, 5),  # an odd small group: the 1 x G reduce
        ((1, 1, 8, 1024), L1, None),  # H non-aligned: 8 rows of one tile-row
        ((1, 1, 512, 1024), L1, None),  # 16 groups of 2
    ],
    ids=[
        "llama",
        "llama_l1_g32",
        "qwen",
        "w8192",
        "ref_4groups",
        "3groups_straddle",
        "odd_g7",
        "odd_g5",
        "h8",
        "16groups",
    ],
)
def test_values(device, max_group, shape, memory, group, fp32):
    if group is not None:
        max_group(group)
    _run(device, shape, memory=memory, fp32=fp32)


@pytest.mark.parametrize(
    "shape,memory,fp32",
    [
        ((1, 1, 32, 8192), L1, False),  # G 32 (a wide slice), 8 float32 tiles a core
        ((1, 1, 32, 8192), L1, True),
        ((1, 1, 32, 4032), L1, False),  # Wt 126: G 21 from 14, 6 tiles a core
        ((1, 1, 288, 8192), DRAM, False),  # 9 groups of 2: the rows path would stream
    ],
    ids=["w8192_l1_g32_dest16", "w8192_l1_g32_dest32", "w4032_l1_g21", "w8192_9groups_of_2"],
)
def test_values_float32(device, shape, memory, fp32):
    """A float32 input: the groups its selection picks, values against float64."""
    _run(device, shape, memory=memory, fp32=fp32, dtype=ttnn.float32)


@pytest.mark.parametrize("shape", [(1, 1, 32, 2048), (1, 1, 32, 4096)], ids=["4tiles_whole_pages", "8tiles_row_read"])
def test_tile_weight(device, shape):
    """A tile-layout weight: whole pages below SPLIT_GAMMA_ROW_READ_MIN_TILES a core, row reads from it."""
    _run(device, shape, tile_weight=True)


@pytest.mark.parametrize("landings", [2, 4])
def test_stick_landings(device, monkeypatch, landings):
    monkeypatch.setattr(artifacts, "SPLIT_GAMMA_STICK_LANDINGS", landings)
    _run(device, (1, 1, 32, 2048), seed=3)


@pytest.mark.parametrize("memory", [DRAM, L1], ids=["dram", "l1"])
def test_residual(device, memory):
    """x + residual, the residual's slice read beside x's into its own allocated ring."""
    shape = (1, 1, 64, 2048)
    tx, tg, x, g = _inputs(device, shape, seed=5, memory=memory)
    tr = torch.randn(*shape, dtype=torch.bfloat16)
    r = ttnn.from_torch(tr, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory)
    assert artifacts.select_blocking(x, g, ttnn.allocate_tensor_on_device(x.spec, device), residual=r).regime == "split"
    out = rms_norm(x, epsilon=1e-5, weight=g, residual_input_tensor=r)
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg, residual=tr))


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp4], ids=["mxint8", "mxfp4"])
def test_mx(device, dtype):
    """An MX input and output on the split path, against the reference rounded to the format."""
    shape = (1, 1, 32, 2048)
    _, tg, x, g = _inputs(device, shape, seed=7, dtype=dtype)
    stored = ttnn.to_torch(x).to(torch.float32)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    assert out.dtype == dtype
    got = ttnn.to_torch(out).double()
    expected = as_stored(reference(stored, 1e-5, weight=tg).float(), dtype).double()
    pcc = pcc_of(got, expected)
    assert pcc >= mx_pcc(dtype), pcc


def test_called_twice(device):
    """Call on A, free the result, call on B: B is checked in full (a core, a semaphore or a ring left over from A
    would leave A's values or hang)."""
    for seed in (21, 22):
        out = _run(device, (1, 1, 128, 4096), seed=seed)
        ttnn.deallocate(out)


# ---------------------------------------------------------------------------
# One device session
# ---------------------------------------------------------------------------


def test_session(device):
    """The split program after a tt-metal program (to_layout round trip) and after the rows path, and a tt-metal
    program (to_layout, untagged transfers) after it; values checked each time."""
    ta = torch.randn(1, 1, 64, 64, dtype=torch.bfloat16)
    a = ttnn.from_torch(ta, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.to_layout(ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(b), ta)
    _run(device, (1, 1, 64, 128), seed=8, expect_split=False)
    tx, tg, x, g = _inputs(device, (1, 1, 32, 2048), seed=9)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
    assert_close(got, reference(tx, 1e-5, weight=tg))
    _run(device, (1, 1, 32, 2560), seed=10)


def test_partial_reduced_gate():
    """Column partials (PARTIAL_REDUCED) on every sharded input and on split slices from
    SPLIT_PARTIAL_REDUCED_MIN_TILES tiles; never on the rows paths, which have no combine."""
    n = artifacts.SPLIT_PARTIAL_REDUCED_MIN_TILES
    assert artifacts.partial_reduced("sharded", 1) and artifacts.partial_reduced("sharded", 64)
    assert not artifacts.partial_reduced("split", n - 1) and artifacts.partial_reduced("split", n)
    assert not artifacts.partial_reduced("resident", 64) and not artifacts.partial_reduced("streamed", 64)
    assert artifacts.gather_tiles(5, reduced=True) == 6 and artifacts.gather_tiles(1, reduced=True) == 2
