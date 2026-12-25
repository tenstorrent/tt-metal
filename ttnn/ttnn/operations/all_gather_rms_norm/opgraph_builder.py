# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""all_gather_rms_norm as a task graph over every chip of a G-chip line (opgraph.py builder).

scheme="gather_mcast" (built, Phase 0): every chip multicasts its raw slice along the line (one stream per direction,
  split over links; the fabric routers copy it into every chip of the range, no worker relay). On every chip one
  stats core per 32-row tile row runs stock ttnn.rms_norm's statistics chain over the FULL gathered row in column
  order (bit-exact requirement: the fp32 sum of squares must be accumulated exactly as stock does), reading the
  landed tiles from DRAM; the normalize (x * 1/RMS * gamma) of every row fans out over all workers.
  The chain of a row is sequential (block by block in column order), so it is modelled per row on one core and
  can only finish after the row's last slice in column order has landed.
scheme="norm_first": the earlier pilot's design (per-chip partials + fp32 stats exchange + gather of normalized
  slices): measured 155 us but NOT bit-exact with stock (sum order differs) -> rejected by the requirement.
"""


def build(g, p, scheme="gather_mcast", cores=110, stats_cores=20, pkt_tiles=6):
    hw, c = g.hw, g.cost
    n = p["shape"]["G"]
    M, Wl = p["shape"]["x_per_chip"]
    Mt, Wt = M // 32, Wl // 32
    tiles = Mt * Wt
    tile_b = 2048
    shard = tiles * tile_b
    pkt = pkt_tiles * tile_b
    n_pkt = -(-shard // pkt)
    chip = lambda i: (0, i)
    links = hw.links
    lands = {i: {} for i in range(n)}  # chip -> slice -> last landing task
    for i in range(n):
        g.task(f"launch_{i}", c.fabric("launch"))
        g.task(f"open_{i}", c.fabric("open"), f"launch_{i}")
        g.task(f"fence_{i}", c.fabric("barrier", 1), f"open_{i}")
        g.task(f"rd_{i}", c.dram_read(tiles, cores=2 * links), f"launch_{i}")

    # multicast stream of slice src in one direction: packets hop chip to chip (router copy), every chip lands it
    def mcast(src, direction, dist):
        step = 1 if direction == "E" else -1
        last = {}
        for k in range(n_pkt):
            nb = min(pkt, shard - k * pkt)
            prev, at = [f"rd_{src}", f"fence_{src}"], src
            for h in range(dist):
                tx = g.task(
                    f"tx_{src}_{k}_{direction}{h}",
                    c.link(nb, packet=None),
                    prev,
                    on=hw.link(direction, k % links, chip(at)),
                    priority=h,
                )
                at += step
                last[at] = tx
                prev = [tx]
        for at, t in last.items():
            lands[at][src] = t

    for i in range(n):
        if i < n - 1:
            mcast(i, "E", n - 1 - i)
        if i > 0:
            mcast(i, "W", i)
    for i in range(n):
        # stats chain per slice in column order (one core per row, all rows in parallel on stats_cores)
        prev = [f"launch_{i}"]
        rows_per = -(-Mt // stats_cores)
        for q in range(n):
            deps = prev + ([lands[i][q]] if q in lands[i] else [])
            g.task(f"rdq_{i}_{q}", c.dram_read(Mt * Wt, cores=stats_cores), deps)
            g.task(f"sq_{i}_{q}", c.compute("square", Mt * Wt, "HiFi4", cores=stats_cores), f"rdq_{i}_{q}")
            prev = [g.task(f"red_{i}_{q}", c.compute("reduce_row", Mt * Wt, "HiFi4", cores=stats_cores), f"sq_{i}_{q}")]
        g.task(f"rinv_{i}", c.compute("rsqrt", Mt, "HiFi4", cores=stats_cores), prev)
        g.task(f"nrd_{i}", c.dram_read(n * tiles, cores=cores), f"rinv_{i}")
        g.task(f"norm_{i}", c.compute("mul", 2 * n * tiles, "HiFi4", cores=cores), f"nrd_{i}")
        last = g.task(f"wr_{i}", c.dram_write(n * tiles, cores=cores), f"norm_{i}")
        g.task(f"close_{i}", c.fabric("close"), [last])
