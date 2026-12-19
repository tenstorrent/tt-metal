# SPDX-License-Identifier: Apache-2.0
"""Resident BF16 W1 for the interior adjacent 384-row DSA windows."""

from pathlib import Path

import ttnn

from ...dense import BF16, coords
from ...gdp.prefill_op import cb, core_set


def split(pair):
    """Q/K/V, index keys and mixing coefficients use X. Only IQ uses LayerNorm(X)."""
    raw, iq = [], []
    assert pair.stage.normalized_cols == (1536, 2112)
    assert pair.decode.cols == pair.layout.readers == 3
    for c, bank, r, _ in pair.layout.assignments:
        stripe = pair.decode.logical_stripe(3 * bank + r)
        (iq if 16 <= stripe < 22 else raw).append(c)
    assert (len(raw), len(iq)) == (18, 6)
    return raw, iq


def fragment(pair, args, helpers, norm, sync):
    _, projected, _, _, rows = args
    assert rows == 384 and len(helpers) == 32 and len(norm) == 24 and sync.counters == 2
    layout, d = pair.layout, pair.decode
    grid = layout.cores
    assert not d.bfp8 and not d.head_waves and d.readers == 3
    here = Path(__file__).parent
    kernels = []

    # Entry NCRISC still publishes panels to LayerNorm via 0/6. The two BRISC
    # groups publish to disjoint W1 subsets via 1/7 and 0/6 respectively.
    sources = {}
    for peers, producers, producer, consumer in zip(
        split(pair), (helpers, norm), ("raw", "qnorm"), ("regular", "up"), strict=True
    ):
        xy = coords(pair.mesh, producers)
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(producers):
            rt[c.x][c.y] = [i, *xy, *sync(c, producer)]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(here / "tile_scatter.cpp"),
                core_ranges=core_set(producers),
                runtime_args=rt,
                compile_time_args=[len(producers)],
                defines=[("NEMO_GDP_PANELS", "1")],
                config=ttnn.WriterConfigDescriptor(),
            )
        )
        for c in peers:
            sources[c.x, c.y] = [len(producers), *xy, *sync(c, consumer)]

    stream = pair.stage.adjacent_schedule in ("overlap", "split")
    groups = 2 if pair.stage.adjacent_schedule == "split" else 1
    flags = [("DSA_STREAM_UP", "1")] if stream else []
    for which in range(groups):
        cores, rd, wr = [], ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, bank, r, vc in layout.assignments:
            stripe = d.logical_stripe(3 * bank + r)
            if stripe % groups != which:
                continue
            cores.append(c)
            weight = [d.weights.buffer_address(), bank, r * (288 + 128) * 2048, vc]
            rd[c.x][c.y] = [*weight, stripe, *sources[c.x, c.y]]
            wr[c.x][c.y] = [projected.buffer_address(), stripe] + (weight if stream else [])
        readers = core_set(cores) if groups == 2 else grid
        if stream:
            # The BRISC fetches X. The NCRISC streams all weights first,
            # then writes results. Stripe parity balances both X and IQ.
            noc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
            rd_config = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc[which])
            wr_config = ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc[1 - which]
            )
        else:
            rd_config = ttnn.ReaderConfigDescriptor()
            wr_config = ttnn.WriterConfigDescriptor()
        kernels.extend(
            [
                ttnn.KernelDescriptor(
                    kernel_source=str(here / "tile_read.cpp"),
                    core_ranges=readers,
                    runtime_args=rd,
                    defines=[("NEMO_GDP_PANELS", "1"), *flags],
                    config=rd_config,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(here / "tile_write.cpp"),
                    core_ranges=readers,
                    runtime_args=wr,
                    compile_time_args=ttnn.TensorAccessorArgs(projected).get_compile_time_args(),
                    defines=flags,
                    config=wr_config,
                ),
            ]
        )
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False, dst_full_sync_en=True
    )
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(here / "tile_compute.cpp"), core_ranges=grid, config=compute, defines=flags
        )
    )
    # The shared 48-tile CB2 is allocated first by Boundary.
    return kernels, [cb(grid, [1], 288, BF16), cb(grid, [16], 12, BF16)], [], [d.weights]
