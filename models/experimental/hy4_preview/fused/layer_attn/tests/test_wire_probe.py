# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""X4's partials in a block format on the fabric, the first two rungs (goal50/x4/NOTES.md):

test_host_format  host only (no program): ttnn's own conversion of [8, 32] tiles to BFP8 and back against the host
                  model of tests/host_wire.py (a shared exponent per 16 columns of a row, sign + 7 bits, round to
                  nearest, the mantissa clamped), element by element: the model the emulation's figures stand on.
test_probe        ONE core of one chip, one compute kernel (kernels/x4_wire_probe.cpp): BFloat16 [8, 32] tiles
                  packed into BFP8 [8, 32] tiles by the PACKER and unpacked back, element by element against the
                  host model: whether the packer and the unpacker take [8, 32] tiles in a block format at all, and
                  how the packer rounds (the host model rounds to nearest; "trunc" is the mantissa cut toward zero).
                  On the mock the program is compiled only.

THE PACKER'S RULE (measured here, one core of chip 0: g50x4_wirep_r1b; fitted, 0 of 4,096 elements differ; it holds for every
pack of BFloat16 values into a BFP8 tile, out of a Float32 DEST and out of a 16-bit DEST alike; bfp8(mode="dev") below):
a block is 16 values of a tile row with the exponent of its largest magnitude; a value s binades below the block's top is
rounded UP in magnitude when what is cut is at least half a step LESS ONE UNIT OF ITS OWN LAST BFloat16 BIT (s = 0: half a
step); a block whose top rounds past 127 takes the next exponent and every value is rounded again by the same rule. Not
round-to-nearest: a one-sided bias, sum of packed magnitudes / sum of magnitudes = 1.0047 (block tops 1.0029), largest error
1.16 % of the top. ttnn's HOST conversion is nearest with ties to even and a clamp: host-packed and device-packed tiles of
the same values differ. goal50/x4/NOTES.md "BFP8 ON THE WIRE: THE VERDICT" has the emulation's figures with this rule.

Lines start with HY4_WIREP."""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

KERNEL = Path(__file__).parent.parent / "kernels" / "x4_wire_probe.cpp"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
ROWS, TILE, TILES = 8, 32, 16  # the O of one partial: [8 heads, 512]
CB_X, CB_WIRE, CB_OUT = 0, 1, 16
pytestmark = pytest.mark.use_module_device


def bfp8(o, mode="nearest"):
    """o [..., 16 n] as BFP8 holds it. Modes: "nearest" the host model of tests/host_wire.py and ttnn's own conversion
    (ties to even, the mantissa clamped at 127); "trunc" the mantissa cut toward zero; "away" nearest with ties AWAY
    from zero, clamped; "dev" what the board's packer does to BFloat16 values (fitted on its packed tiles, exact on
    them): a value s binades below its block's top is rounded UP when what is cut is at least half a step less one
    unit of its own last BFloat16 bit (half a step for s = 0), and a block whose top rounds past the mantissa's
    maximum takes the next exponent and is rounded again by the same rule."""
    b = o.reshape(*o.shape[:-1], -1, 16)
    mag = b.abs().double()
    amax = mag.amax(-1, keepdim=True)
    step = torch.pow(2.0, torch.floor(torch.log2(amax.clamp(min=1e-30))) - 6)
    away = lambda v: torch.floor(v + 0.5)
    if mode == "nearest":
        q = torch.round(mag / step).clamp_(max=127.0) * step
    elif mode == "trunc":
        q = torch.floor(mag / step).clamp_(max=127.0) * step
    elif mode == "away":
        q = away(mag / step).clamp_(max=127.0) * step
    else:  # "dev": the rule fitted on the board's packed tiles (the first runs of this test, g50x4_wirep_r1b)
        e = torch.floor(torch.log2(amax.clamp(min=1e-300)))
        own = torch.floor(torch.log2(mag.clamp(min=1e-300)))

        def at(exp):
            st = torch.pow(2.0, exp - 6)
            s = (exp - own).clamp(min=0)
            m = mag / st
            whole = torch.floor(m)
            cut = m - whole
            half = torch.where(s >= 1, 0.5 - torch.pow(2.0, -(s + 1)), torch.full_like(s, 0.5))
            return whole + ((cut >= half) & (cut > 0)).double(), st

        q1, st1 = at(e)
        carry = q1.amax(-1, keepdim=True) > 127.0
        q2, st2 = at(e + 1)
        q = torch.where(carry, q2 * st2, q1 * st1)
    return (torch.where(amax > 0, q, torch.zeros_like(q)) * torch.sign(b)).float().reshape(o.shape)


MODELS = ("nearest", "trunc", "away", "dev")
SAVE = os.environ.get(
    "HY4_WIREP_SAVE", ""
)  # a file for the values, the packed tiles and the unpacked ones of every run


def values(seed=0):
    """[8, 512] BFloat16 values as the O of a partial may hold them: every block of 16 with its own scale and a
    spread of 2^-7 .. 1 inside it, zeros, one block of zeros, one block of one sign, values at a block's top."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(ROWS, TILE * TILES, generator=g)
    x = x * torch.pow(2.0, torch.randint(-7, 1, x.shape, generator=g).float())
    x = x * torch.pow(2.0, torch.randint(-12, 9, (ROWS, TILES * 2, 1), generator=g).float()).expand(-1, -1, 16).reshape(
        x.shape
    )
    x[0, :16] = 0.0
    x[1, 16:32] = x[1, 16:32].abs()
    x[2, 32:40] = 0.0
    x[3, 48:64] = torch.tensor([1.9921875, -1.984375, 1.0, 0.5, 0.0078125, 0.01171875, -0.99609375, 1.5] * 2)
    return x.to(torch.bfloat16).float()


def test_host_format():
    tile = ttnn.Tile([ROWS, TILE])
    for seed in range(4):
        x = values(seed)
        t = ttnn.from_torch(
            x.reshape(1, 1, *x.shape).contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, tile=tile
        )
        got = ttnn.to_torch(t).float().reshape(x.shape)
        want = bfp8(x)
        differ = int((got != want).sum())
        logger.info(
            f"HY4_WIREP host format seed {seed}: ttnn's BFP8 [8, 32] tiles against the host model: {differ} of {x.numel()} "
            f"elements differ (against the truncating model {int((got != bfp8(x, 'trunc')).sum())}); largest |error| / block max "
            f"{float(((got - x).abs().reshape(ROWS, -1, 16) / x.abs().reshape(ROWS, -1, 16).amax(-1, keepdim=True).clamp(min=1e-30)).max()):.5f}"
        )
        assert differ == 0, (seed, differ)


class Probe:
    def __init__(self, device, core=(0, 0), fp32_dest=True):
        self.device = device
        core = ttnn.CoreCoord(*core)
        self.cores = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)})
        self.tile = ttnn.Tile([ROWS, TILE])
        config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.cores, (ROWS, TILE * TILES), ttnn.ShardOrientation.ROW_MAJOR),
        )
        make = lambda dtype: ttnn.from_torch(
            torch.zeros(ROWS, TILE * TILES),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=config,
            tile=self.tile,
        )
        self.x, self.wire, self.out = make(ttnn.bfloat16), make(ttnn.bfloat8_b), make(ttnn.bfloat16)
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL),
            core_ranges=self.cores,
            compile_time_args=[CB_X, CB_WIRE, CB_OUT, TILES],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest, math_approx_mode=False
            ),
        )
        cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(CB_X, self.x),
            ttnn.cb_descriptor_from_sharded_tensor(CB_WIRE, self.wire),
            ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, self.out),
        ]
        self.sizes = [(cb.total_size, [(f.buffer_index, f.page_size) for f in cb.format_descriptors]) for cb in cbs]
        self.program = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)
        self.io = [self.x, self.wire, self.out]

    def run(self, x):
        host = ttnn.from_torch(x.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=self.tile)
        ttnn.copy_host_to_device_tensor(host, self.x)
        if MOCK:
            ttnn.experimental.prepare_generic_op(self.io, self.program)
            return None, None
        ttnn.generic_op(self.io, self.program)
        ttnn.synchronize_device(self.device)
        shape = (ROWS, TILE * TILES)
        return ttnn.to_torch(self.wire).float().reshape(shape), ttnn.to_torch(self.out).float().reshape(shape)

    def close(self):
        for t in self.io:
            ttnn.deallocate(t)


@pytest.mark.parametrize("fp32_dest", [True, False], ids=["dest32", "dest16"])
def test_probe(device, fp32_dest):
    probe = Probe(device, fp32_dest=fp32_dest)
    logger.info(
        f"HY4_WIREP probe [{'Float32' if fp32_dest else '16-bit'} DEST]: buffers (bytes, [(index, page)]) {probe.sizes}"
    )
    assert probe.sizes[1][1][0][1] == 272, "a BFP8 [8, 32] tile is 16 exponent bytes + 256 mantissa bytes"
    try:
        for seed in range(2):
            x = values(seed)
            wire, out = probe.run(x)
            if MOCK:
                logger.info("HY4_WIREP probe: compiled on the mock")
                return
            near, trunc = bfp8(x), bfp8(x, "trunc")
            n = x.numel()
            if SAVE:
                kept = torch.load(SAVE) if os.path.exists(SAVE) else {}
                kept[(bool(fp32_dest), seed)] = dict(x=x.clone(), wire=wire.clone(), out=out.clone())
                torch.save(kept, SAVE)
            counts = {m: int((wire != bfp8(x, m)).sum()) for m in MODELS}
            logger.info(
                f"HY4_WIREP probe [{'Float32' if fp32_dest else '16-bit'} DEST] seed {seed}: elements of {n} where the packed tiles "
                f"differ from each host model: {counts}"
            )
            rel = lambda a: float(
                (
                    (a - x).abs().reshape(ROWS, -1, 16)
                    / x.abs().reshape(ROWS, -1, 16).amax(-1, keepdim=True).clamp(min=1e-30)
                ).max()
            )
            logger.info(
                f"HY4_WIREP probe [{'Float32' if fp32_dest else '16-bit'} DEST] seed {seed}: the packed BFP8 tiles (as ttnn decodes "
                f"them) against the host model: nearest {int((wire != near).sum())} of {n} differ, truncating {int((wire != trunc).sum())} "
                f"differ; largest |error| / block max {rel(wire):.5f} (the model: {rel(near):.5f}); unpacked back to BFloat16 against the "
                f"packed tiles: {int((out != wire).sum())} of {n} differ; mean of packed / value over the block tops "
                f"{float((wire.abs().reshape(ROWS, -1, 16).amax(-1) / x.abs().reshape(ROWS, -1, 16).amax(-1).clamp(min=1e-30))[x.abs().reshape(ROWS, -1, 16).amax(-1) > 0].mean()):.5f}"
            )
            bad = (wire != near).nonzero()[:6].tolist()
            if bad:
                logger.info(
                    "HY4_WIREP probe first differing (row, column, value, packed, nearest, truncating): "
                    + str(
                        [
                            (r, c, float(x[r, c]), float(wire[r, c]), float(near[r, c]), float(trunc[r, c]))
                            for r, c in bad
                        ]
                    )
                )
            assert int((out != wire).sum()) == 0, "the unpacker's values are not the packed tiles'"
            assert min(counts.values()) == 0, f"the packer is none of the host models: {counts}"
    finally:
        probe.close()
