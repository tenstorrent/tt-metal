"""DRAM-streaming matmul building block (probe version): hub multicasts a [32, K] activation to W worker cores
placed next to the 8 DRAM banks; each worker streams its column slice of W from its bank (column-major tiles) and
sends its output tiles back to the hub. One generic_op program."""
from dataclasses import dataclass

import torch

import ttnn

KDIR = "models/autoports/google_gemma_4_12b_it/tt/kernels"
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}

# NOC0-optimal DRAM worker per bank on the p300c 11x10 grid (bank i -> core); queried from the device.
BANK_ANCHORS_NOC0 = [(0, 9), (0, 0), (0, 7), (0, 3), (7, 9), (7, 1), (7, 6), (7, 4)]


def bank_workers(per_bank, exclude=(), mode="row", xmax=10):
    """Pick `per_bank` cores per DRAM bank. mode "row": the bank's NOC0-optimal core and the next cores east in the
    same row (DRAM responses then travel one row link, no column sharing). mode "near": nearest cores in the
    columns next to the DRAM column (measured slower: responses share column links)."""
    taken = set(exclude)
    out = [[] for _ in range(8)]
    if mode == "row":
        # east of the anchor up to xmax, then west of it (same row either way)
        for b, (ax, ay) in enumerate(BANK_ANCHORS_NOC0):
            xs = list(range(ax, xmax + 1)) + list(range(ax - 1, -1, -1))
            for x in xs:
                if len(out[b]) == per_bank:
                    break
                if (x, ay) not in taken:
                    out[b].append((x, ay))
                    taken.add((x, ay))
            assert len(out[b]) == per_bank, "row full"
        return out
    for rnd in range(per_bank):
        for b, (ax, ay) in enumerate(BANK_ANCHORS_NOC0):
            cols = (0, 1) if ax == 0 else (7, 6)
            best = None
            for x in cols:
                for y in range(10):
                    if (x, y) in taken:
                        continue
                    d = abs(y - ay) * 1.0 + (0 if x == cols[0] else 1.5)
                    if best is None or d < best[0]:
                        best = (d, (x, y))
            taken.add(best[1])
            out[b].append(best[1])
    return out


def split_cols(n, parts):
    base, rem = divmod(n, parts)
    return [base + (1 if i < rem else 0) for i in range(parts)]


@dataclass
class SmmLayout:
    workers: list  # [(x, y)] in worker order
    banks: list  # bank per worker
    col0: list
    ncols: list
    tile_off: list  # tile offset of the worker's slice inside its bank shard
    tiles_per_bank: int
    interleave: int = 0  # >0: block size (tiles) at which a bank's workers interleave their slices


def make_layout(Kt, Nt, per_bank, interleave=0, mode="row"):
    bw = bank_workers(per_bank, mode=mode)
    workers, banks = [], []
    for b in range(8):
        for c in bw[b]:
            workers.append(c)
            banks.append(b)
    nc = split_cols(Nt, len(workers))
    col0 = [sum(nc[:i]) for i in range(len(nc))]
    tile_off, per_bank_used = [], [0] * 8
    for i, b in enumerate(banks):
        tile_off.append(per_bank_used[b])
        per_bank_used[b] += nc[i] * Kt
    if interleave:
        assert len(set(nc)) == 1, "interleaved layout needs equal columns per worker"
        rank = [banks[:i].count(banks[i]) for i in range(len(banks))]
        tile_off = [r * interleave for r in rank]
    return SmmLayout(workers, banks, col0, nc, tile_off, max(per_bank_used), interleave)


def shuffle_weight(w, lay, Kt):
    """w: [K, N] torch -> [tiles_per_bank*32, 8*32] host tensor whose bank-b column holds the bank's slices
    as a vertical stack of tiles in (worker, column, k) order."""
    K, N = w.shape
    out = torch.zeros(lay.tiles_per_bank * 32, 8 * 32, dtype=w.dtype)
    wt = w.reshape(Kt, 32, N // 32, 32)  # [kt, r, nt, c]
    P = {b: lay.banks.count(b) for b in set(lay.banks)}
    for i, b in enumerate(lay.banks):
        seq = torch.cat([wt[:, :, n, :].reshape(Kt * 32, 32) for n in range(lay.col0[i], lay.col0[i] + lay.ncols[i])])
        if not lay.interleave:
            t = lay.tile_off[i]
            out[t * 32 : t * 32 + seq.shape[0], b * 32 : (b + 1) * 32] = seq
        else:
            B = lay.interleave
            for j in range(seq.shape[0] // (32 * B)):
                t = lay.tile_off[i] + j * P[b] * B
                out[t * 32 : (t + B) * 32, b * 32 : (b + 1) * 32] = seq[j * 32 * B : (j + 1) * 32 * B]
    return out


def upload_weight(mesh, host, dtype, tiles_per_bank, mesh_mapper=None):
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [tiles_per_bank * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = ttnn.from_torch(
        host, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=mesh_mapper or ttnn.ReplicateTensorToMesh(mesh)
    )
    return ttnn.to_device(t, mesh, memory_config=mem)


def core_l1_mem(core, shape_hw):
    cr = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*core), ttnn.CoreCoord(*core))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cr, list(shape_hw), ttnn.ShardOrientation.ROW_MAJOR),
    )


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])


def build_smm_program(
    mesh,
    x,
    w,
    out,
    lay,
    Kt,
    wdtype,
    hub,
    rect,
    block_tiles,
    num_bufs=6,
    reader_noc=0,
    fidelity=ttnn.MathFidelity.HiFi2,
    fp32_acc=True,
    skip_math=False,
):
    tb = TILE_BYTES[wdtype]
    block_bytes = block_tiles * tb
    pages = 1
    while block_bytes // pages > 16384 or block_bytes % pages:
        pages += 1
    page_bytes = block_bytes // pages
    (rx0, ry0), (rx1, ry1) = rect
    rect_cores = [(xx, yy) for xx in range(rx0, rx1 + 1) for yy in range(ry0, ry1 + 1)]
    hub_in_rect = hub in rect_cores
    assert all(c in rect_cores for c in lay.workers)
    workers = crs(lay.workers)
    rect_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(rx0, ry0), ttnn.CoreCoord(rx1, ry1))})
    rect_and_hub = rect_crs if hub_in_rect else rect_crs.merge(crs([hub]))
    v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    hv = v(hub)
    m0, m1 = v((rx0, ry0)), v((rx1, ry1))

    CB_IN0, CB_W, CB_OUT = 0, 1, 2
    bf16_tile = ttnn.TileDescriptor(32, 32, False)

    def cbd(cb_id, dtype, page, ntiles, cores):
        return ttnn.CBDescriptor(
            total_size=page * ntiles,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page)],
        )

    cbs = [
        cbd(CB_IN0, ttnn.bfloat16, 2048, Kt, rect_and_hub),
        cbd(CB_W, wdtype, tb, block_tiles * num_bufs, workers),
        cbd(CB_OUT, ttnn.bfloat16, 2048, 2, workers),
    ]
    SEM_IN0, SEM_G = 0, 1
    sems = [
        ttnn.SemaphoreDescriptor(id=SEM_IN0, core_ranges=rect_and_hub, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_G, core_ranges=crs([hub]), initial_value=0),
    ]

    rd_rt = ttnn.RuntimeArgs()
    wr_rt = ttnn.RuntimeArgs()
    cp_rt = ttnn.RuntimeArgs()
    w_addr = w.buffer_address()
    out_addr = out.buffer_address()
    for i, c in enumerate(lay.workers):
        nblocks = lay.ncols[i] * Kt // block_tiles
        vc = (lay.banks[i] + i) & 0x3
        stride = block_tiles * tb * (lay.banks.count(lay.banks[i]) if lay.interleave else 1)
        if lay.interleave:
            assert lay.interleave == block_tiles
        rd_rt[c[0]][c[1]] = [lay.banks[i], w_addr + lay.tile_off[i] * tb, nblocks, vc, stride]
        wr_rt[c[0]][c[1]] = [lay.ncols[i], hv.x, hv.y, out_addr, lay.col0[i]]
        cp_rt[c[0]][c[1]] = [lay.ncols[i]]
    hub_rt = ttnn.RuntimeArgs()
    hub_rt[hub[0]][hub[1]] = [x.buffer_address(), m0.x, m0.y, m1.x, m1.y, len(rect_cores)]

    noc_r = ttnn.NOC.RISCV_0_default if reader_noc == 0 else ttnn.NOC.RISCV_1_default
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/smm_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            compile_time_args=[CB_W, block_tiles, tb, page_bytes, pages, num_bufs],
            runtime_args=rd_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc_r),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/smm_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            compile_time_args=[CB_IN0, CB_OUT, Kt, 2048, SEM_IN0, SEM_G],
            runtime_args=wr_rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0,
                noc=ttnn.NOC.RISCV_1_default if reader_noc == 0 else ttnn.NOC.RISCV_0_default,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/smm_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            compile_time_args=[CB_IN0, CB_W, CB_OUT, Kt, block_tiles],
            runtime_args=cp_rt,
            defines=[("SMM_SKIP_MATH", "1")] if skip_math else [],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32_acc),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/smm_hub.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs([hub]),
            compile_time_args=[CB_IN0, Kt * 2048, SEM_IN0, SEM_G, len(lay.workers)],
            runtime_args=hub_rt,
            defines=[("HUB_IN_RECT", "1")] if hub_in_rect else [],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
            ),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
