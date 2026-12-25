# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""all_gather_rms_norm as a task graph over every chip of a G-chip line (opgraph.py builder).

scheme="norm_first" (the built design): each chip reads its slice, squares + row-reduces it on `cores` workers,
  relays its fp32 per-row partials (M * 4 B * col_groups) one hop at a time along the line, then normalizes its own
  slice, writes it, and the ports all-gather the normalized slices by store-and-forward relay (DRAM -> link -> DRAM).
scheme="gather_first": the ports all-gather the raw slices at once; each chip then normalizes the full gathered row
  (4x the compute, plus reading the gathered rows back from DRAM); the stats are computed from the landed data.
Packets of `pkt_tiles` bf16 tiles (W-gather chunks: runs of pages in one DRAM bank within a row, 5-6 tiles here).
"""


def build(g, p, scheme="norm_first", cores=100, pkt_tiles=5, col_groups=6):
    hw, c = g.hw, g.cost
    n = p["shape"]["G"]
    M, Wl = p["shape"]["x_per_chip"]
    tiles = (M // 32) * (Wl // 32)
    tile_b = 2048
    shard = tiles * tile_b
    pkt = pkt_tiles * tile_b
    n_pkt = -(-shard // pkt)
    chip = lambda i: (0, i)
    links = hw.links
    lands = {i: [] for i in range(n)}
    ready = {}
    for i in range(n):
        g.task(f"launch_{i}", c.fabric("launch"))
        g.task(f"open_{i}", c.fabric("open"), f"launch_{i}")
        g.task(f"fence_{i}", c.fabric("barrier", 1), f"open_{i}")
        g.task(f"rd_{i}", c.dram_read(tiles, cores=cores), f"launch_{i}")
        if scheme == "norm_first":
            g.task(f"sq_{i}", c.compute("square", tiles, "HiFi4", cores=cores), f"rd_{i}")
            g.task(f"red_{i}", c.compute("reduce_row", tiles, "HiFi4", cores=cores), f"sq_{i}")
    if scheme == "norm_first":
        # stats relay: one small packet per hop per direction, store-and-forward
        stat_b = M * 4 * col_groups
        got = {i: [f"red_{i}"] for i in range(n)}
        for direction, rng in (("E", range(n - 1)), ("W", range(n - 1, 0, -1))):
            prev = None
            for i in rng:
                j = i + 1 if direction == "E" else i - 1
                needs = [f"red_{i}", f"fence_{i}"] + ([prev] if prev else [])
                tx = g.task(
                    f"stx_{direction}{i}", c.link(stat_b, packet="unicast"), needs, on=hw.link(direction, 0, chip(i))
                )
                prev = g.task(f"sland_{direction}{i}", c.fabric("relay"), tx)
                got[j].append(prev)
        for i in range(n):
            g.task(f"rinv_{i}", c.compute("rsqrt", (M // 32), "HiFi4", cores=min(cores, M // 32)), got[i])
            g.task(f"norm_{i}", c.compute("mul", 2 * tiles, "HiFi4", cores=cores), f"rinv_{i}")
            ready[i] = g.task(f"wr_{i}", c.dram_write(tiles, cores=cores), f"norm_{i}")
    else:
        for i in range(n):
            ready[i] = g.task(f"own_{i}", c.dram_write(tiles, cores=cores), f"rd_{i}")

    # store-and-forward all-gather of the shards along the line, packets split over links
    def relay(src, direction, dist):
        step = 1 if direction == "E" else -1
        for k in range(n_pkt):
            nb = min(pkt, shard - k * pkt)
            prev, at = [ready[src], f"fence_{src}"], src
            for h in range(dist):
                tx = g.task(
                    f"tx_{src}_{k}_{direction}{h}",
                    c.link(nb, packet=None),
                    prev,
                    on=hw.link(direction, k % links, chip(at)),
                    priority=h,
                )
                at += step
                land = g.task(f"land_{src}_{k}_{direction}{h}", c.fabric("relay"), tx)
                lands[at].append(land)
                prev = [land]

    for i in range(n):
        if i < n - 1:
            relay(i, "E", n - 1 - i)
        if i > 0:
            relay(i, "W", i)
    for i in range(n):
        if scheme == "gather_first":
            g.task(f"rdall_{i}", c.dram_read(tiles * n, cores=cores), lands[i])
            g.task(f"sqall_{i}", c.compute("square", tiles * n, "HiFi4", cores=cores), f"rdall_{i}")
            g.task(f"redall_{i}", c.compute("reduce_row", tiles * n, "HiFi4", cores=cores), f"sqall_{i}")
            g.task(f"normall_{i}", c.compute("mul", 2 * tiles * n, "HiFi4", cores=cores), f"redall_{i}")
            last = g.task(f"wrall_{i}", c.dram_write(tiles * n, cores=cores), f"normall_{i}")
            g.task(f"close_{i}", c.fabric("close"), [last])
        else:
            # the own slice was written by the workers; remote slices land straight in the output
            g.task(f"wrrem_{i}", c.dram_write(0 if False else 1, cores=1), lands[i])
            g.task(f"close_{i}", c.fabric("close"), [f"wrrem_{i}"] + lands[i])
