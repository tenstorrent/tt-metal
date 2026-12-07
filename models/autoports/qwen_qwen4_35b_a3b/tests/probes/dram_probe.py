# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DRAM read-rate probe on the 1x4 QB2 mesh: R readers per bank at chosen logical cores, each streaming its bank into
an L1 ring in blocks (2 blocks in flight, transaction ids), on NOC0 or NOC1 (per reader). Reports GB/s per chip
(host wall time of N back-to-back programs, minus nothing: each program moves ~MB_PER_READER per reader).

python tests/probes/dram_probe.py  (via tools/devjob.sh)"""
import os
import time

import ttnn

KSRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t BLK = get_compile_time_arg_val(0);      // bytes per block
    constexpr uint32_t TXN = get_compile_time_arg_val(1);      // bytes per transaction
    constexpr uint32_t SLOTS = get_compile_time_arg_val(2);    // ring blocks
    constexpr uint32_t NBLK = get_compile_time_arg_val(3);     // blocks per run
    constexpr uint32_t SPAN = get_compile_time_arg_val(4);     // bytes of the bank region cycled over
    constexpr uint32_t INFL = get_compile_time_arg_val(5);     // blocks in flight
    constexpr uint32_t STRIDE = get_compile_time_arg_val(6);   // bytes between consecutive blocks of a reader
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t vc = get_arg_val<uint32_t>(2);
    const uint32_t off0 = get_arg_val<uint32_t>(3);
    const uint32_t ring = get_write_ptr(0);
    const uint64_t dram = get_noc_addr_from_bank_id<true>(bank, 0);
    noc_async_read_one_packet_set_state<true>(dram, TXN, vc);
    uint32_t src = off0, slot = 0;
    for (uint32_t b = 0; b < NBLK; ++b) {
        const uint32_t trid = (b % INFL) + 1;
        if (b >= INFL) {
            noc_async_read_barrier_with_trid(trid);
        }
        noc_async_read_set_trid(trid);
        uint32_t dst = ring + slot * BLK;
        for (uint32_t t = 0; t < BLK / TXN; ++t) {
            noc_async_read_one_packet_with_state_with_trid<false, false>(dram, base + src, dst, trid);
            src += TXN;
            dst += TXN;
        }
        src += STRIDE - BLK;
        if (src >= SPAN) src = off0 % STRIDE;
        slot = slot + 1 == SLOTS ? 0 : slot + 1;
    }
    for (uint32_t t = 1; t <= INFL; ++t) noc_async_read_barrier_with_trid(t);
    noc_async_read_set_trid(0);
    noc_async_read_one_packet_set_state<true>(dram, 64, 1);
}
"""


def rpb_of(assign):
    return max(sum(1 for _, b, _ in assign if b == bb) for bb in range(8))


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def run(mesh, src, assign, *, blk=32768, txn=16384, slots=3, mb=4, inflight=2, iters=10, ilv=False):
    """assign: [((x, y), bank, noc)] -> GB/s per chip"""
    span = SPAN_BYTES // blk * blk
    nblk = mb * 1024 * 1024 // blk
    kernels = []
    for noc in (0, 1):
        mine = [(c, b) for c, b, n in assign if n == noc]
        if not mine:
            continue
        rt = ttnn.RuntimeArgs()
        idx_in_bank = {}
        for (x, y), b in mine:
            pass
        for i, ((x, y), b) in enumerate(mine):
            j = [c for c, bb, _ in assign if bb == b].index((x, y))
            rt[x][y] = [b, src.buffer_address(), b & 3, (j * blk) if ilv else (i * 7 * blk) % span]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KSRC,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs([c for c, _ in mine]),
                compile_time_args=[blk, txn, slots, nblk, span, inflight, blk * (rpb_of(assign) if ilv else 1)],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0 if noc == 0 else ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
                ),
            )
        )
    cores = crs([c for c, _, _ in assign])
    cbs = [
        ttnn.CBDescriptor(
            total_size=blk * slots,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=blk)],
        )
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([src, src], prog)
    ttnn.synchronize_device(mesh)
    tw = time.perf_counter()
    while time.perf_counter() - tw < WARM_S:
        for _ in range(20):
            ttnn.generic_op([src, src], prog)
        ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.generic_op([src, src], prog)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t0) / iters
    total = len(assign) * nblk * blk
    return total / dt / 1e9, dt * 1e6


SPAN_BYTES = 16 * 1024 * 1024
WARM_S = float(os.environ.get("PROBE_WARM_S", "0"))


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    try:
        n = SPAN_BYTES * 8 // 4
        src = ttnn.empty((1, n // 1024, 1024), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        g = mesh.compute_with_storage_grid_size()
        W, H = int(g.x), int(g.y)
        opt0 = {0: (0, 9), 1: (0, 0), 2: (0, 7), 3: (0, 3), 4: (7, 9), 5: (7, 1), 6: (7, 6), 7: (7, 4)}
        opt1 = {0: (0, 0), 1: (0, 8), 2: (0, 2), 3: (0, 5), 4: (7, 0), 5: (7, 8), 6: (7, 2), 7: (7, 5)}

        def place(rpb, mode, nocmix):
            """rpb readers per bank; mode: 'row' (+x along the bank row), 'col' (+y/-y next rows), 'opt01'
            (NOC0-optimal cell then NOC1-optimal cell, then row); nocmix: fraction string 'r0' all noc0, 'r1' all
            noc1, 'm21' 2:1 noc1:noc0 by reader index"""
            taken, out = set(), []
            for b in range(8):
                cells = []
                bx0, by0 = opt0[b]
                if mode == "row":
                    cand = [(bx0 + i, by0) for i in range(W - bx0)]
                elif mode == "opt01":
                    cand = (
                        [opt0[b], opt1[b]]
                        + [(opt0[b][0] + i, opt0[b][1]) for i in range(1, W - bx0)]
                        + [(opt1[b][0] + i, opt1[b][1]) for i in range(1, W - bx0)]
                    )
                else:  # col
                    cand = [(bx0, by0)] + [(bx0 + dx, by0 + dy) for dx in range(0, 3) for dy in (1, -1, 2, -2)]
                for c in cand:
                    if len(cells) == rpb:
                        break
                    if 0 <= c[0] < W and 0 <= c[1] < H and c not in taken:
                        taken.add(c)
                        cells.append(c)
                assert len(cells) == rpb, (b, cells)
                for i, c in enumerate(cells):
                    if nocmix == "r0":
                        noc = 0
                    elif nocmix == "r1":
                        noc = 1
                    elif nocmix == "m21":
                        noc = 0 if (i + b) % 3 == 0 else 1
                    else:  # alt: noc by index parity
                        noc = i % 2
                    out.append((c, b, noc))
            return out

        tests = []
        for rpb in (1, 2, 3, 4):
            for mode in ("row", "opt01", "col"):
                for mix in ("r0", "r1", "m21", "alt"):
                    if rpb == 1 and mode != "row":
                        continue
                    tests.append((rpb, mode, mix))
        sel = os.environ.get("PROBE_SEL")
        for rpb, mode, mix in tests:
            if sel and sel not in f"{rpb}{mode}{mix}":
                continue
            a = place(rpb, mode, mix)
            for blk, txn, infl in [
                tuple(int(v) for v in q.split(":"))
                for q in os.environ.get("PROBE_BLK", "32768:16384:2,16384:8192:3,16384:16384:2,65536:16384:2").split(
                    ","
                )
            ]:
                try:
                    for ilv in (False, True):
                        res = [
                            run(
                                mesh,
                                src,
                                a,
                                blk=blk,
                                txn=txn,
                                inflight=infl,
                                slots=max(3, infl + 1),
                                mb=max(1, 96 // (8 * rpb)),
                                ilv=ilv,
                            )
                            for _ in range(5)
                        ]
                        g = sorted(r[0] for r in res)
                        print("   trials", [round(r[0]) for r in res])
                        print(
                            f"PROBE rpb={rpb} mode={mode} noc={mix} blk={blk} txn={txn} infl={infl} ilv={int(ilv)}: "
                            f"max {g[-1]:.1f} med {g[2]:.1f} min {g[0]:.1f} GB/s/chip",
                            flush=True,
                        )
                except Exception as e:  # noqa: BLE001
                    print("PROBE FAIL", rpb, mode, mix, e, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
