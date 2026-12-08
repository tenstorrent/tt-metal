# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""swa_halo_attention as an opgraph task graph: one SP line (2 chips, axis 0) of the LoudBox.

pipeline_spec.py refuses this op (sharded ring tensors, a data-dependent gather of key tiles, a fused softmax),
so the design is written here as tasks. Per chip: a ready handshake, a fabric send of the peer's halo + ring
rows (<= 13 kv tile-rows of 20 bf16 tiles) over `links` links, a ring core (bf8 ring read + convert + scratch
write, then the ring write), and the workers: each streams Q per (query tile, head), its kv band (re-read factor
`kv_reads`), the window attention compute, and the out writes.

Run: python3 .claude/tools/perf_calculator/opgraph.py <op>/perf/opgraph_problem.json <op>/perf/opgraph_builder.py
     [--opt kv_reads=5] [--opt cores=116] [--opt fidelity=HiFi4]"""

Q_BYTES = 16 * 2560 * 192 * 2
KV_BYTES = 2 * 2560 * 320 * 2
OUT_BYTES = 2560 * 2048 * 2
RING_BYTES = 2 * 4 * 10 * 1088
QT, HEADS = 80, 16
ITEMS = QT * HEADS


def build(g, p, kv_reads=5.0, cores=116, fidelity="HiFi4", halo_rows=13, rounds=4):
    hw, c = g.hw, g.cost
    lo, hi = hw.axis(0)["directions"]
    links = hw.links
    for r in range(2):
        ch = (r, 0)
        d = hi if r == 0 else lo
        g.task(f"launch_{r}", c.fabric("launch"))
        g.task(f"open_{r}", c.fabric("open"), f"launch_{r}")
        g.task(f"fence_{r}", c.fabric("barrier", 1), f"open_{r}")
        g.task(f"first_{r}", c.fabric("first_packet"), f"fence_{r}")
        dram = hw.dram(ch)
        # halo: the sender reads its kv rows then sends them
        per_link = halo_rows * 20 * 2048 // links
        rd_h = g.task(f"rd_halo_{r}", c.dram_stream(halo_rows * 20 * 2048), f"launch_{r}", on=dram)
        for l in range(links):
            tx = g.task(
                f"tx_{r}_{l}",
                c.link(per_link, payload=2048, packet="unicast", hops=1),
                [rd_h, f"first_{r}"],
                on=hw.link(d, l, ch),
            )
            g.task(f"land_{r}_{l}", c.fabric("hop"), tx)
        # ring core: old ring read + convert + scratch write
        rr = g.task(f"ring_rd_{r}", c.dram_stream(RING_BYTES), f"launch_{r}", on=dram)
        rc = g.task(f"ring_cv_{r}", c.compute("add", 80, "LoFi"), rr, on=hw.compute(cores, ch))
        g.task(f"ring_wr_{r}", c.dram_stream(80 * 2048, write=True), rc, on=dram)
        # workers, in `rounds` waves so reads, compute and writes overlap
        prev_c = f"launch_{r}"
        for w in range(rounds):
            frac = 1.0 / rounds
            rd = g.task(
                f"rd_{r}_{w}",
                c.dram_stream(int((Q_BYTES + KV_BYTES * kv_reads) * frac)),
                f"launch_{r}" if w == 0 else f"rd_{r}_{w-1}",
                on=dram,
            )
            it = int(ITEMS * frac)
            mm = g.task(f"mm_{r}_{w}", c.matmul(it * 50, fidelity, cores=cores), [rd, prev_c], on=hw.compute(0, ch))
            sm1 = g.task(f"mask_{r}_{w}", c.compute("add", it * 6, "LoFi", cores=cores), mm, on=hw.compute(0, ch))
            sm2 = g.task(
                f"max_{r}_{w}", c.compute("reduce_row", it * 6, "LoFi", cores=cores), sm1, on=hw.compute(0, ch)
            )
            sm3 = g.task(f"sub_{r}_{w}", c.compute("sub", it * 6, "LoFi", cores=cores), sm2, on=hw.compute(0, ch))
            sm4 = g.task(f"exp_{r}_{w}", c.compute("exp", it * 6, "LoFi", cores=cores), sm3, on=hw.compute(0, ch))
            sm5 = g.task(
                f"sum_{r}_{w}", c.compute("reduce_row", it * 6, "LoFi", cores=cores), sm4, on=hw.compute(0, ch)
            )
            sm6 = g.task(f"norm_{r}_{w}", c.compute("mul", it * 4, "LoFi", cores=cores), sm5, on=hw.compute(0, ch))
            prev_c = sm6
            g.task(f"wr_{r}_{w}", c.dram_stream(int(OUT_BYTES * frac), write=True), sm6, on=dram)
