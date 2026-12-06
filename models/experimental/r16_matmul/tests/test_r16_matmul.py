# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.experimental.r16_matmul.r16_matmul import (
    input_memory_configs,
    make_plan,
    output_memory_config,
    r16_matmul,
)

TILE = 32


def _pcc(x, y):
    return torch.corrcoef(torch.stack([x.flatten().float(), y.flatten().float()]))[0, 1].item()


def _worst_tile_pcc(out, ref):
    m, n = out.shape[-2:]
    tiles = lambda t: t.reshape(m // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3).reshape(-1, TILE * TILE)
    return min(_pcc(o, r) for o, r in zip(tiles(out), tiles(ref)))


def _run(device, m, n, k, fidelity, placement, max_cores=None, seed=0, fp32=False):
    torch.manual_seed(seed)
    a = torch.randn(1, 1, m, k).to(torch.bfloat16)
    b = torch.randn(1, 1, k, n).to(torch.bfloat16)
    a_config = b_config = out_config = ttnn.DRAM_MEMORY_CONFIG
    if placement == "l1":
        a_config = b_config = out_config = ttnn.L1_MEMORY_CONFIG
    elif placement == "sharded":
        a_config, b_config = input_memory_configs(device, m, n, k, max_cores, fp32)
        out_config = output_memory_config(device, m, n, k, max_cores, fp32)
    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=a_config)
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=b_config)
    out = ttnn.to_torch(
        r16_matmul(ta, tb, math_fidelity=fidelity, fp32_dest_acc_en=fp32, memory_config=out_config, max_cores=max_cores)
    )
    return out.float(), a.float() @ b.float()


# The bar is per tile, so a single misplaced or stale tile fails even in a large output.
# Dst accumulates in bfloat16, which bounds accuracy for long K; LoFi drops operand mantissa bits.
PCC_BAR = {
    ttnn.MathFidelity.LoFi: 0.9995,
    ttnn.MathFidelity.HiFi2: 0.9997,
    ttnn.MathFidelity.HiFi3: 0.9997,
    ttnn.MathFidelity.HiFi4: 0.9997,
}


@pytest.mark.parametrize(
    "m, n, k, max_cores",
    [
        (64, 64, 160, 1),  # one combo, odd k tile count
        (64, 128, 96, 1),  # two combos
        (64, 256, 96, 1),  # four combos: Dst full with one row pair
        (128, 128, 64, 1),  # two row pairs interleaved in one Dst block
        (256, 64, 64, 1),  # four row pairs: four Dst blocks of one combo
        (256, 256, 128, 1),  # several Dst blocks in sequence
        (192, 64, 64, 1),  # three row pairs
        (1536, 512, 96, 64),  # the same on the full grid
        (192, 384, 224, 64),  # non power-of-two tile counts, region groups split into rectangles
        (256, 512, 256, 64),
    ],
)
@pytest.mark.parametrize("fidelity", list(PCC_BAR), ids=lambda f: f.name)
def test_region_shapes(device, m, n, k, max_cores, fidelity):
    out, ref = _run(device, m, n, k, fidelity, "dram", max_cores)
    assert _worst_tile_pcc(out, ref) > PCC_BAR[fidelity]


def test_shape_grid(device):
    """Every M x N of a list of sizes: region and block shapes that no other test names."""
    sizes = [64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
    fidelities = list(PCC_BAR)
    wrong = []
    for i, (m, n) in enumerate((m, n) for m in sizes for n in sizes):
        k, fidelity = (64, 96, 160)[i % 3], fidelities[i % len(fidelities)]
        out, ref = _run(device, m, n, k, fidelity, "dram", seed=i)
        if _worst_tile_pcc(out, ref) <= PCC_BAR[fidelity]:
            wrong.append((m, n, k, fidelity.name))
    assert not wrong


@pytest.mark.parametrize("placement", ["dram", "l1", "sharded"])
@pytest.mark.parametrize(
    "m, n, k, fidelity",
    [
        (1024, 1024, 1024, ttnn.MathFidelity.HiFi4),
        (1024, 1024, 1024, ttnn.MathFidelity.LoFi),
        (2048, 2048, 512, ttnn.MathFidelity.HiFi2),
        (512, 2048, 1024, ttnn.MathFidelity.HiFi2),
    ],
    ids=lambda v: v.name if isinstance(v, ttnn.MathFidelity) else str(v),
)
def test_full_grid(device, placement, m, n, k, fidelity):
    if placement == "sharded" and input_memory_configs(device, m, n, k) is None:
        pytest.skip("regions do not fill whole grid rows for this shape")
    out, ref = _run(device, m, n, k, fidelity, placement)
    assert _worst_tile_pcc(out, ref) > PCC_BAR[fidelity]


@pytest.mark.parametrize(
    "m, n, k, max_cores, placement",
    [
        (64, 64, 160, 1, "dram"),  # one combo
        (64, 128, 96, 1, "dram"),  # two combos: a float32 Dst is full
        (128, 256, 1024, 1, "dram"),  # several Dst blocks, long K
        (1024, 1024, 1024, 64, "sharded"),
        (2048, 2048, 512, 64, "sharded"),
    ],
)
# HiFi4 is left out: the FPU's float32 accumulation gives a rare wrong element in its fourth phase.
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi3], ids=lambda f: f.name)
def test_fp32_accumulation(device, m, n, k, max_cores, placement, fidelity):
    out, ref = _run(device, m, n, k, fidelity, placement, max_cores, fp32=True)
    bf16_out, _ = _run(device, m, n, k, fidelity, placement, max_cores)
    assert _worst_tile_pcc(out, ref) > 0.9999
    if k >= 512:
        # Rounding in a bfloat16 Dst grows with K; float32 removes most of it.
        assert (out - ref).pow(2).mean() < 0.5 * (bf16_out - ref).pow(2).mean()


def _ones_after_twos(device, m, n, k, fidelity, a_config, b_config, out_config, dtype=ttnn.bfloat16, fp32=False):
    """Output of all-1 operands, run right after all-2 operands with the same placement.

    Strip memory keeps the previous run's operands, so an early read goes unnoticed whenever two
    runs use the same data. Here every k half read early adds 16 to an output element.
    """

    def run(value):
        ta, tb = (
            ttnn.from_torch(
                torch.full(shape, value),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=config,
            )
            for shape, config in (((1, 1, m, k), a_config), ((1, 1, k, n), b_config))
        )
        return ttnn.to_torch(
            r16_matmul(ta, tb, math_fidelity=fidelity, fp32_dest_acc_en=fp32, memory_config=out_config)
        ).float()

    run(2.0)
    return run(1.0)


@pytest.mark.parametrize(
    "m, n, k",
    [
        (1024, 1024, 1024),
        (512, 2048, 1024),
        (2048, 2048, 512),
        (768, 768, 512),  # regions on 6 x 6 of the 8 x 8 cores
    ],
)
@pytest.mark.parametrize("fp32", [False, True], ids=["bf16_dst", "fp32_dst"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8"])
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2], ids=lambda f: f.name)
def test_no_operand_read_before_arrival(device, m, n, k, fp32, dtype, fidelity):
    """A core must not unpack strip data that is still on its way."""
    a_config, b_config = input_memory_configs(device, m, n, k, None, fp32)
    out_config = output_memory_config(device, m, n, k, None, fp32)
    out = _ones_after_twos(device, m, n, k, fidelity, a_config, b_config, out_config, dtype, fp32)
    assert torch.equal(out, torch.full_like(out, float(k)))


@pytest.mark.parametrize(
    "m, n, k",
    [
        (1024, 1024, 1024),
        (512, 2048, 1024),
        (2048, 512, 1024),
        (192, 384, 224),  # region groups split into rectangles: some cores send both strips
    ],
)
@pytest.mark.parametrize("placement", ["dram", "l1", "a_sharded", "b_sharded"])
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi4], ids=lambda f: f.name)
def test_no_unsharded_operand_read_before_arrival(device, m, n, k, placement, fidelity):
    """The same for strips that are read from an unsharded tensor.

    Both mover kernels of a sender's core read such a strip, each its share. A chunk must not be
    sent, or counted on the sender itself, before both shares have landed.
    """
    unsharded = ttnn.L1_MEMORY_CONFIG if placement == "l1" else ttnn.DRAM_MEMORY_CONFIG
    a_config = b_config = unsharded
    if placement in ("a_sharded", "b_sharded"):
        sharded = input_memory_configs(device, m, n, k)
        if sharded is None:
            pytest.skip("regions do not fill whole grid rows for this shape")
        a_config, b_config = (sharded[0], unsharded) if placement == "a_sharded" else (unsharded, sharded[1])
    out = _ones_after_twos(device, m, n, k, fidelity, a_config, b_config, unsharded)
    assert torch.equal(out, torch.full_like(out, float(k)))


@pytest.mark.parametrize(
    "m, n, k, max_cores, placement",
    [
        (64, 64, 160, 1, "dram"),  # one combo
        (64, 256, 96, 1, "dram"),  # four combos, stream schedule
        (128, 128, 96, 1, "dram"),  # reuse schedule
        (256, 256, 128, 1, "dram"),  # several Dst blocks
        (192, 384, 224, 64, "dram"),
        (1024, 1024, 1024, 64, "l1"),
        (1024, 1024, 1024, 64, "sharded"),
        (2048, 2048, 512, 64, "sharded"),
    ],
)
@pytest.mark.parametrize("bfp8", ["a", "b", "ab"])
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2], ids=lambda f: f.name)
def test_bfp8_operands(device, m, n, k, max_cores, placement, bfp8, fidelity):
    torch.manual_seed(0)
    a_config = b_config = out_config = ttnn.L1_MEMORY_CONFIG if placement == "l1" else ttnn.DRAM_MEMORY_CONFIG
    if placement == "sharded":
        a_config, b_config = input_memory_configs(device, m, n, k, max_cores)
        out_config = output_memory_config(device, m, n, k, max_cores)
    ta, tb = (
        ttnn.from_torch(
            torch.randn(shape),
            dtype=ttnn.bfloat8_b if operand in bfp8 else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=config,
        )
        for operand, shape, config in (("a", (1, 1, m, k), a_config), ("b", (1, 1, k, n), b_config))
    )
    # The reference multiplies the operands as the device holds them, after bfloat8_b rounding.
    ref = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    out = ttnn.to_torch(r16_matmul(ta, tb, math_fidelity=fidelity, memory_config=out_config, max_cores=max_cores))
    assert _worst_tile_pcc(out.float(), ref) > PCC_BAR[fidelity]


@pytest.mark.parametrize("k", [64, 1024])
@pytest.mark.parametrize(
    "a_dtype, b_dtype",
    [(ttnn.bfloat16, ttnn.bfloat16), (ttnn.bfloat8_b, ttnn.bfloat8_b), (ttnn.bfloat8_b, ttnn.bfloat16)],
    ids=["bf16", "bfp8", "mixed"],
)
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2], ids=lambda f: f.name)
def test_relay_mode(device, k, a_dtype, b_dtype, fidelity):
    """Regions 2 tiles tall and 8 wide with the relay placement: B in two halves, A passed along rows.

    The previous run leaves 2s in every strip and the checked run sends 1s, so a read of a chunk
    that has not arrived, on any core of a chain, shows as a wrong element.
    """
    m, n = 512, 2048
    a_config, b_config = input_memory_configs(device, m, n, k, relay=True)
    out_config = output_memory_config(device, m, n, k)

    def run(value):
        ta, tb = (
            ttnn.from_torch(
                torch.full(shape, value), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
            )
            for shape, dtype, config in (((1, 1, m, k), a_dtype, a_config), ((1, 1, k, n), b_dtype, b_config))
        )
        return ttnn.to_torch(r16_matmul(ta, tb, math_fidelity=fidelity, memory_config=out_config)).float()

    run(2.0)
    out = run(1.0)
    assert torch.equal(out, torch.full_like(out, float(k)))

    torch.manual_seed(k)
    ta, tb = (
        ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        for shape, dtype, config in (((1, 1, m, k), a_dtype, a_config), ((1, 1, k, n), b_dtype, b_config))
    )
    ref = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    out = ttnn.to_torch(r16_matmul(ta, tb, math_fidelity=fidelity, memory_config=out_config))
    assert _worst_tile_pcc(out.float(), ref) > PCC_BAR[fidelity]


@pytest.mark.parametrize(
    "m, n, k, regions",
    [
        (1024, 1024, 1024, (8, 8)),
        (2048, 512, 1024, (8, 8)),
        (768, 768, 512, (6, 6)),  # fits the grid; a plan with 48 cores does not
        (256, 1024, 1024, (8, 4)),  # fits with half the cores of a plan that does not
        (1024, 256, 1024, (4, 8)),  # more row pairs per core, so that the region rows fit
        (2048, 128, 512, (2, 32)),  # does not fit: a plan that fits has a quarter of the cores
        (512, 4096, 256, (64, 1)),  # nothing fits: the plan that reads least
    ],
)
def test_plan_choice(m, n, k, regions):
    plan = make_plan(m, n, k, 64)
    assert (plan.regions_x, plan.regions_y) == regions


def test_relay_placement_only_for_narrow_regions(device):
    assert input_memory_configs(device, 1024, 1024, 1024, relay=True) is None
    assert input_memory_configs(device, 512, 2048, 1024, relay=True) is not None


def test_bfp8_leaves_unpackers_usable(device):
    """bfloat8_b unpacking moves the unpackers' tile offsets; ttnn.matmul needs them back at 0."""
    torch.manual_seed(0)
    m = n = k = 512
    ta, tb = (
        ttnn.from_torch(torch.randn(1, 1, 512, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(2)
    )
    ref = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    r16_matmul(ta, tb, math_fidelity=ttnn.MathFidelity.HiFi2)
    stock = ttnn.to_torch(ttnn.matmul(ta, tb, dtype=ttnn.bfloat16))
    assert _worst_tile_pcc(stock.float(), ref) > 0.999


def test_matches_stock_matmul(device):
    """Same fidelity and Dst format as ttnn.matmul, so the results agree far closer than either does with fp32."""
    m, n, k = 256, 512, 256
    torch.manual_seed(0)
    a = torch.randn(1, 1, m, k).to(torch.bfloat16)
    b = torch.randn(1, 1, k, n).to(torch.bfloat16)
    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, packer_l1_acc=False
    )
    stock = ttnn.to_torch(ttnn.matmul(ta, tb, compute_kernel_config=config))
    out = ttnn.to_torch(r16_matmul(ta, tb, math_fidelity=ttnn.MathFidelity.HiFi4))
    assert _pcc(out, stock) > 0.99998


def test_program_cache_reuse(device):
    """A cached program must pick up new tensor addresses and data, not replay the first call."""
    m, n, k = 256, 512, 256
    results = []
    for seed in range(3):
        out, ref = _run(device, m, n, k, ttnn.MathFidelity.HiFi4, "sharded", seed=seed)
        results.append(_worst_tile_pcc(out, ref))
    assert min(results) > PCC_BAR[ttnn.MathFidelity.HiFi4]


def test_repeat_is_deterministic(device):
    m, n, k = 1024, 1024, 256
    first, _ = _run(device, m, n, k, ttnn.MathFidelity.LoFi, "sharded")
    for _ in range(20):
        again, _ = _run(device, m, n, k, ttnn.MathFidelity.LoFi, "sharded")
        assert torch.equal(first, again)


@pytest.mark.parametrize(
    "m, n, k, message",
    [
        (48, 64, 64, "M="),
        (64, 96, 64, "N="),
        (64, 64, 2048, "K="),
        (64, 64, 80, "K="),
    ],
)
def test_rejects_unsupported_shapes(expect_error, m, n, k, message):
    with expect_error(ValueError, message):
        make_plan(m, n, k, 64)
