# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E9: the L1 of the dispatch column (logical x 13 on the QB's 14 x 10 Tensix grid) that fast dispatch leaves.

  test_e9_inventory   which column cores are claimable as service cores (FD's own and the RT-profiler core are not),
                      their virtual NoC coordinates and the L1 a claim's allocator offers (run with
                      TT_LOGGER_LEVEL=Debug to also see FD's "Allocated ... Core" lines)
  test_e9_bw          NoC bandwidth from the worker grid into raw L1 windows of the spare column cores
                      (kernels/e9_noc.cpp), vs the same pattern into worker cores of column 12

  scripts/run_safe_pytest_fanout.sh --chip N models/demos/moe_block/lab_ergo/test_e9_dispatch_l1.py -s
Env: E9_CLK_MHZ (default 1350: the wall clock runs at AICLK).
"""
import os

import pytest
import torch
import ttnn
from loguru import logger

KDIR = "models/demos/moe_block/lab_ergo/kernels/"
MB = 1 << 20
CLK = float(os.environ.get("E9_CLK_MHZ", "1350")) * 1e6
# The raw window on a target core: above anything a worker program allocates bottom-up in these tests (one 64 KB CB),
# below the L1 top (1536 KB).
WIN, SPAN = 512 * 1024, 768 * 1024
CHUNK = 16 * 1024
_lab = ttnn._ttnn.operations.experimental.moe_block


def _crs(coords):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coords])


def _spares(device):
    claimable, claimed = _lab._lab_svc_cores(device, 0, 0)
    return [tuple(c) for c in claimable], [tuple(c) for c in claimed]


def run_pattern(device, pairs, mode, noc, per_core_bytes, chunk=CHUNK):
    """pairs: [((sx, sy) logical sender, (vx, vy) virtual target)]; every sender moves per_core_bytes.
    Returns (aggregate GB/s over max(t1) - min(t0), per-core GB/s list)."""
    n = per_core_bytes // chunk
    senders = [s for s, _ in pairs]
    out = ttnn.from_torch(torch.zeros(1, 1, len(pairs), 16, dtype=torch.int32), dtype=ttnn.uint32,
                          layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    crs = _crs(senders)
    # generic_op wants >= 2 io tensors
    dummy = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rt = ttnn.RuntimeArgs()
    # spread the senders that share a target over its window
    slot = {}
    for i, ((sx, sy), (tx, ty)) in enumerate(pairs):
        k = slot.get((tx, ty), 0)
        slot[(tx, ty)] = k + 1
        rt[sx][sy] = [out.buffer_address(), i, tx, ty, WIN + (k * chunk) % SPAN, SPAN - (k * chunk) % SPAN, chunk, n, mode]
    ct = [0] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    k = ttnn.KernelDescriptor(
        kernel_source=KDIR + "e9_noc.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1
        ),
    )
    cb = ttnn.CBDescriptor(total_size=chunk, core_ranges=crs,
                           format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, chunk)])
    prog = ttnn.ProgramDescriptor(kernels=[k], cbs=[cb], semaphores=[])
    ttnn.generic_op([dummy, out], prog)  # warm (compile)
    ttnn.generic_op([dummy, out], prog)
    r = ttnn.to_torch(out).reshape(len(pairs), 16).to(torch.int64) & 0xFFFFFFFF
    t0 = r[:, 0] | (r[:, 1] << 32)
    t1 = r[:, 2] | (r[:, 3] << 32)
    dur = (t1 - t0).double() / CLK
    agg = len(pairs) * n * chunk / ((t1.max() - t0.min()).double().item() / CLK) / 1e9
    per = (n * chunk / dur / 1e9).tolist()
    ttnn.deallocate(out)
    return agg, per


def test_e9_inventory(device):
    grid = device.compute_with_storage_grid_size()
    claimable, claimed = _spares(device)
    logger.info(f"E9 compute grid {grid.x}x{grid.y}; claimable service cores ({len(claimable)}): {claimable}")
    logger.info(f"E9 already claimed: {claimed}")
    col = sorted({c[0] for c in claimable})
    allc = [(col[0], y) for y in range(10)] if col else []
    fd = [c for c in allc if c not in [(x, y) for x, y, *_ in claimable]]
    logger.info(f"E9 column {col}: not claimable (FD + RT profiler): {fd}")
    # claim one, read its allocator's capacity, allocate the lot, release
    x, y = claimable[0][:2]
    _lab._lab_svc_claim(device, 0, 0, [[x, y]])
    _, claimed = _spares(device)
    avail = [c[4] for c in claimed if (c[0], c[1]) == (x, y)][0]
    a = _lab._lab_svc_alloc(device, 0, 0, x, y, 1 * MB)
    logger.info(f"E9 claimed ({x},{y}): allocator offers {avail} B ({avail / 1024:.1f} KB); a 1 MB allocation -> "
                f"0x{a:x}..0x{a + MB:x}")
    _lab._lab_svc_release(device, 0, 0, [[x, y]])


def test_e9_bw(device):
    grid = device.compute_with_storage_grid_size()
    claimable, _ = _spares(device)
    spare_v = [(c[2], c[3]) for c in claimable]
    S = len(spare_v)
    workers = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    col12 = [device.worker_core_from_logical_core(ttnn.CoreCoord(grid.x - 1, y)) for y in range(grid.y)]
    base_v = [(v.x, v.y) for v in col12][:S]
    base_l = [(grid.x - 1, y) for y in range(grid.y)][:S]
    logger.info(f"E9 {S} spare targets {spare_v}; baseline last-column targets {base_v}")
    rows = []

    def rec(tag, pairs, mode, noc, per_core):
        agg, per = run_pattern(device, pairs, mode, noc, per_core)
        per = sorted(per)
        rows.append((tag, "write" if mode == 0 else "read", noc, len(pairs), agg, per[len(per) // 2], per[0]))
        logger.info(f"E9 {tag:28s} {'W' if mode == 0 else 'R'} noc{noc} senders {len(pairs):3d}: aggregate "
                    f"{agg:7.1f} GB/s, per sender median {per[len(per) // 2]:6.2f} min {per[0]:6.2f}")

    for mode in (0, 1):
        for noc in (0, 1):
            # one sender, near (logical x 12) and far (x 0), into one spare core
            rec("1 -> 1 spare, near", [((grid.x - 1, 5), spare_v[S // 2])], mode, noc, 4 * MB)
            rec("1 -> 1 spare, far", [((0, 5), spare_v[S // 2])], mode, noc, 4 * MB)
            # k senders into one spare core: its ingest limit
            for k in (4, 16):
                snd = [w for w in workers if w[0] < grid.x - 1][:k]
                rec(f"{k} -> 1 spare", [(s, spare_v[S // 2]) for s in snd], mode, noc, 1 * MB)
            # the whole grid (minus the baseline column) into all spares, round robin
            snd = [w for w in workers if w[0] < grid.x - 1]
            rec(f"grid -> {S} spares", [(s, spare_v[i % S]) for i, s in enumerate(snd)], mode, noc, 1 * MB)
            rec(f"grid -> {S} col-10 workers", [(s, base_v[i % S]) for i, s in enumerate(snd)], mode, noc, 1 * MB)

    logger.info("E9 table: pattern | op | noc | senders | aggregate GB/s | median per sender | min per sender")
    for r in rows:
        logger.info(f"E9 | {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.1f} | {r[5]:.2f} | {r[6]:.2f}")


def run_check(device, sender, target_v, addr, nbytes, mode, seed, chunk=CHUNK):
    """mode 2: fill [addr, addr + nbytes) of the target with a pattern; mode 3: count the words that differ."""
    out = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32,
                          layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dummy = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    crs = _crs([sender])
    rt = ttnn.RuntimeArgs()
    rt[sender[0]][sender[1]] = [out.buffer_address(), 0, target_v[0], target_v[1], addr, nbytes, chunk,
                                nbytes // chunk, mode, seed]
    k = ttnn.KernelDescriptor(
        kernel_source=KDIR + "e9_noc.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=[0] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()), runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
    cb = ttnn.CBDescriptor(total_size=chunk, core_ranges=crs,
                           format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, chunk)])
    ttnn.generic_op([dummy, out], ttnn.ProgramDescriptor(kernels=[k], cbs=[cb], semaphores=[]))
    bad = int(ttnn.to_torch(out).reshape(16)[6].item())
    ttnn.deallocate(out)
    return bad


def _claimed(device):
    return {(c[0], c[1]): c for c in _spares(device)[1]}


def test_e9_services(device):
    """The prefill runner's H2D (token ids) and D2H (layer acks) services on one chip: which core each claims, what
    its claim's allocator still offers, and whether ~our~ L1 window on the same core and the service coexist."""
    E9_ROW = int(os.environ.get("E9_H2D_ROW", "2560"))  # ids a chip: chunk 10240 / SP 4
    before = _claimed(device)
    claimable0 = _spares(device)[0]
    logger.info(f"E9 svc: claimable before {len(claimable0)}, claimed {list(before)}")

    spec = ttnn.TensorSpec(shape=ttnn.Shape([1, 1, 1, E9_ROW]), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           buffer_type=ttnn.BufferType.DRAM)
    page = E9_ROW * 4
    h2d = ttnn.H2DStreamService(mesh_device=device, global_spec=spec, fifo_size_bytes=8 * page,
                                max_socket_page_size_bytes=page)  # runner: + metadata + worker sync
    hc = h2d.get_service_core(ttnn.MeshCoordinate(0, 0))
    after_h2d = _claimed(device)
    hv = [c for k, c in after_h2d.items() if k not in before]
    logger.info(f"E9 svc: H2D service core {hc} -> {hv}; socket page {page} B; its data CB (64 slots cap) "
                f"<= {min(64, 1426 * 1024 // page) * page / 1024:.0f} KB")
    d2h = None
    try:
        d2h = ttnn.D2HStreamService(device, global_spec=None, fifo_size_bytes=64 * 1024, metadata_size_bytes=16,
                                    metadata_ring=True)
        dc = d2h.get_service_core(ttnn.MeshCoordinate(0, 0))
        after = _claimed(device)
        dv = [c for k, c in after.items() if k not in after_h2d]
        logger.info(f"E9 svc: D2H service core {dc} -> {dv}; slots {d2h.get_slot_count()}, metadata ring slots "
                    f"{d2h.get_metadata_ring_slots()}")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"E9 svc: D2H failed: {e}")
    logger.info(f"E9 svc: claimable now {len(_spares(device)[0])}")

    # our window: the top WIN_KB of the H2D core (the claim's allocator hands out top-down; the service's CBs grow
    # bottom-up from the unreserved base and are not in that allocator)
    win = int(os.environ.get("E9_WIN_KB", "640")) * 1024
    x, y, vx, vy, avail = hv[0]
    a = _lab._lab_svc_alloc(device, 0, 0, x, y, win)
    logger.info(f"E9 svc: H2D core allocator offered {avail} B; our window 0x{a:x}..0x{a + win:x} ({win // 1024} KB)")
    assert run_check(device, (0, 0), (vx, vy), a, win, 2, 0x5EED0000) == 0

    torch.manual_seed(0)
    mapper = ttnn.create_mesh_mapper(device, ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate()] * 2))
    for i in range(20):
        src = torch.randint(0, 2**31, (1, 1, 1, E9_ROW), dtype=torch.int32)
        h2d.forward_to_tensor(ttnn.from_torch(src, spec=spec, mesh_mapper=mapper))
        h2d.barrier()
        got = ttnn.to_torch(ttnn.get_device_tensors(h2d.get_backing_tensor())[0]).view(-1).to(torch.int64)
        assert torch.equal(got, src.view(-1).to(torch.int64)), f"H2D iter {i}: data mismatch"
    bad = run_check(device, (0, 0), (vx, vy), a, win, 3, 0x5EED0000)
    logger.info(f"E9 svc: 20 H2D transfers verified; our window after them: {bad} bad words")
    assert bad == 0


def test_e9_windows(device):
    """Fill windows of the dispatch column's L1 with a pattern, run a workload through fast dispatch, check them:
    every claimable core (claimed, the whole allocator range), the RT-profiler core (raw 0x20000..top) and the
    dispatcher core above its buffers (raw, E9_DISP_LO..top; dispatch_mem_map.cpp: dispatch CB 512 KB +
    dispatch_s 32 KB + DPRINT cache 64 KB from ~0x1c000 end near 0xb4000)."""
    claimable, _ = _spares(device)
    col = claimable[0][0]
    v = lambda y: device.worker_core_from_logical_core(ttnn.CoreCoord(col, y))  # noqa: E731
    top = 1536 * 1024
    disp_lo = int(os.environ.get("E9_DISP_LO", str(0xC0000)), 0)
    wins = []
    for x, y, vx, vy, _ in claimable:
        _lab._lab_svc_claim(device, 0, 0, [[x, y]])
        avail = [c[4] for c in _spares(device)[1] if (c[0], c[1]) == (x, y)][0]
        size = avail // CHUNK * CHUNK
        a = _lab._lab_svc_alloc(device, 0, 0, x, y, size)
        wins.append((f"claimed ({x},{y})", (vx, vy), a, size))
    pv = v(9)
    wins.append((f"RT-profiler ({col},9)", (pv.x, pv.y), 0x20000, (top - 0x20000) // CHUNK * CHUNK))
    dv = v(1)
    wins.append((f"dispatcher ({col},1)", (dv.x, dv.y), disp_lo, (top - disp_lo) // CHUNK * CHUNK))
    total = 0
    for i, (tag, tv, a, size) in enumerate(wins):
        assert run_check(device, (0, 0), tv, a, size, 2, 0xA5000000 + i) == 0
        total += size
        logger.info(f"E9 win {tag:22s} virt {tv}: 0x{a:x}..0x{a + size:x} ({size / 1024:.0f} KB) filled")
    logger.info(f"E9 win total {total / MB:.2f} MB")

    # a workload through fast dispatch: matmuls, eltwise, reads back (completion queue), program cache hits
    torch.manual_seed(0)
    a_t = torch.randn(1, 1, 1024, 2048)
    b_t = torch.randn(1, 1, 2048, 1024)
    ta = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ref = a_t @ b_t
    for it in range(int(os.environ.get("E9_ITERS", "100"))):
        c = ttnn.matmul(ta, tb)
        d = ttnn.add(c, c)
        if it % 10 == 0:
            got = ttnn.to_torch(d).float() / 2
            err = ((got - ref).norm() / ref.norm()).item()
            assert err < 2e-2, f"iter {it}: matmul rel err {err}"
        ttnn.deallocate(c)
        ttnn.deallocate(d)
    ttnn.synchronize_device(device)

    bads = []
    for i, (tag, tv, a, size) in enumerate(wins):
        bad = run_check(device, (0, 0), tv, a, size, 3, 0xA5000000 + i)
        bads.append(bad)
        logger.info(f"E9 win {tag:22s}: {bad} bad words after the workload")
    for x, y, *_ in claimable:
        _lab._lab_svc_release(device, 0, 0, [[x, y]])
    assert all(b == 0 for b in bads[:-1]), "a claimed or RT-profiler window changed"
    assert bads[-1] == 0, "the dispatcher core's window changed"


def _mesh_check(mesh, tv, a, size, mode, seed, chunk=CHUNK):
    """run_check on every chip of a mesh at once (SPMD generic_op); returns the bad-word count a chip."""
    mk = lambda: ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32,  # noqa: E731
                                 layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    out, dummy = mk(), mk()
    crs = _crs([(0, 0)])
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [out.buffer_address(), 0, tv[0], tv[1], a, size, chunk, size // chunk, mode, seed]
    k = ttnn.KernelDescriptor(
        kernel_source=KDIR + "e9_noc.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=[0] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()), runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
    cb = ttnn.CBDescriptor(total_size=chunk, core_ranges=crs,
                           format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, chunk)])
    ttnn.generic_op([dummy, out], ttnn.ProgramDescriptor(kernels=[k], cbs=[cb], semaphores=[]))
    return [int(ttnn.to_torch(t).reshape(16)[6].item()) for t in ttnn.get_device_tensors(out)]


from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params  # noqa: E402


@pytest.mark.parametrize("mesh_device, device_params", [((1, 4), torus_x_device_params())],
                         indirect=["mesh_device", "device_params"])
def test_e9_mesh(mesh_device, device_params):
    """The QB 1x4 with the E6 fabric (2D torus X): what each chip's dispatch column offers, and the same windows as
    test_e9_windows kept intact across a fabric workload (all_gather) + matmuls.
    Run with the full box: TT_MESH_GRAPH_DESC_PATH=models/demos/moe_block/lab_ergo/qb_1x4_ring_mgd.textproto
    scripts/run_safe_pytest.sh models/demos/moe_block/lab_ergo/test_e9_dispatch_l1.py::test_e9_mesh -s"""
    mesh = mesh_device
    C = mesh.shape[1]
    per = []
    for c in range(C):
        claimable, claimed = _lab._lab_svc_cores(mesh, 0, c)
        per.append([tuple(x[:4]) for x in claimable])
        logger.info(f"E9 mesh chip (0,{c}): claimable {len(claimable)} {[tuple(x[:2]) for x in claimable]}")
    assert all(p == per[0] for p in per), "chips differ in their claimable cores / virtual coordinates"
    col = per[0][0][0]
    v = lambda y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(col, y))  # noqa: E731
    top = 1536 * 1024
    wins = []
    for x, y, vx, vy in per[0]:
        addrs = []
        for c in range(C):
            _lab._lab_svc_claim(mesh, 0, c, [[x, y]])
            avail = [z[4] for z in _lab._lab_svc_cores(mesh, 0, c)[1] if (z[0], z[1]) == (x, y)][0]
            size = avail // CHUNK * CHUNK
            addrs.append((_lab._lab_svc_alloc(mesh, 0, c, x, y, size), size))
        assert all(a == addrs[0] for a in addrs), f"({x},{y}): allocations differ across chips {addrs}"
        wins.append((f"claimed ({x},{y})", (vx, vy), *addrs[0]))
    pv, dv = v(9), v(1)
    wins.append((f"RT-profiler ({col},9)", (pv.x, pv.y), 0x20000, (top - 0x20000) // CHUNK * CHUNK))
    wins.append((f"dispatcher ({col},1)", (dv.x, dv.y), 0xC0000, (top - 0xC0000) // CHUNK * CHUNK))
    for i, (tag, tv, a, size) in enumerate(wins):
        assert _mesh_check(mesh, tv, a, size, 2, 0xB6000000 + i) == [0] * C
    logger.info(f"E9 mesh: {len(wins)} windows, {sum(w[3] for w in wins) / MB:.2f} MB a chip, filled on {C} chips")

    torch.manual_seed(0)
    x_t = torch.randn(1, 1, 256, 8192)
    tx = ttnn.from_torch(x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3))
    a_t, b_t = torch.randn(1, 1, 1024, 2048), torch.randn(1, 1, 2048, 1024)
    ta = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    tb = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    for it in range(int(os.environ.get("E9_ITERS", "50"))):
        g = ttnn.all_gather(tx, dim=3, cluster_axis=1, topology=ttnn.Topology.Ring)
        m = ttnn.matmul(ta, tb)
        if it % 10 == 0:
            got = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).float()
            assert torch.allclose(got, x_t.bfloat16().float()), f"iter {it}: all_gather mismatch"
        ttnn.deallocate(g)
        ttnn.deallocate(m)
    ttnn.synchronize_device(mesh)

    bad_any = False
    for i, (tag, tv, a, size) in enumerate(wins):
        bad = _mesh_check(mesh, tv, a, size, 3, 0xB6000000 + i)
        bad_any |= any(bad)
        logger.info(f"E9 mesh win {tag:22s} 0x{a:x} {size // 1024} KB: bad words per chip {bad}")
    for x, y, *_ in per[0]:
        for c in range(C):
            _lab._lab_svc_release(mesh, 0, c, [[x, y]])
    assert not bad_any
