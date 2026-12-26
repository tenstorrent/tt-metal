# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""full_packets premise: fabric stream rate per link vs packetization, on the op's (1,4) FABRIC_2D mesh, 2 links.

Line-end chips 0 and 3 each stream n_units x 55 cores x 32 KB per link (port cores (11, l), as the op) into chip 1 / 2's
matmul-rect cores (row-major index % 2 == l of the 11x10 rect), landing at the same L1 address. Schemes:
  tiles  12288/12288/8192 B per core (the op's)       bytes  P/P/rest per core
  full   the stream cut at P, 2-chunk scatter write at core boundaries
Run:  FP_SCHEMES=tiles,full scripts/tt-probe.sh matmul_reduce_scatter with: import runpy; runpy.run_path(<this file>)['main']()
"""
import hashlib
import json
import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

torch = __import__("importlib").import_module("torch")  # noqa: E402  (host-side bench; no global torch import in ttnn)
import ttnn  # noqa: E402
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache  # noqa: E402

HERE = Path(__file__).parent
KDIR = HERE / "bench_kernels"
SCHEMES = os.environ.get("FP_SCHEMES", "tiles,full,bytes").split(",")
N_UNITS = int(os.environ.get("FP_UNITS", "3"))
NH = int(os.environ.get("FP_NH", "4"))
PIECE = 32768
SRC_BYTES = 2 * PIECE
SHARD = SRC_BYTES + N_UNITS * PIECE
GX, GY = 12, 10
PORT_X, L = 11, 2


def _node(m, c):
    return m.get_fabric_node_id(ttnn.MeshCoordinate(0, c))


def served(l):
    rect = [(x, y) for y in range(10) for x in range(11)]
    return [c for i, c in enumerate(rect) if i % L == l]


def piece_words():
    return torch.arange(PIECE // 4, dtype=torch.int64).to(torch.int32) * 7 + 12345


def make_scratch(m):
    words = SHARD // 4
    host = torch.zeros((4, GX * GY, words), dtype=torch.int32)
    pw = piece_words()
    host[:, :, : PIECE // 4] = pw
    host[:, :, PIECE // 4 : SRC_BYTES // 4] = pw
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = ttnn.from_torch(
        host.reshape(4 * GX * GY, words),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=m,
        memory_config=mc,
        mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0),
    )
    return t


def build(m, scratch, sem, scheme, payload):
    sc = {"tiles": 0, "bytes": 1, "full": 2}[scheme]
    P = int(os.environ.get("FP_TILE_PKT", "12288")) if scheme == "tiles" else payload
    base = int(scratch.buffer_address())
    ctr = int(ttnn.get_global_semaphore_address(sem))
    virt = lambda x, y: m.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    ports = [ttnn.CoreCoord(PORT_X, l) for l in range(L)]
    pcrs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in ports])
    md = ttnn.MeshProgramDescriptor()
    for c in range(4):
        prog = ttnn.ProgramDescriptor()
        key = f"fp_bench|{scheme}|{N_UNITS}|{NH}|{c}|{os.environ.get('FP_TILE_PKT', '12288')}"
        prog.custom_program_hash = int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], "little") >> 1
        rt = ttnn.RuntimeArgs()
        if c in (0, 3):
            dst = 1 if c == 0 else 2
            sn, dn = _node(m, c), _node(m, dst)
            link_ids = ttnn.get_forwarding_link_indices(m, sn, dn)
            assert len(link_ids) >= L, link_ids
            for l, core in enumerate(ports):
                cores = served(l)
                pv = virt(PORT_X, l)
                args = [
                    len(cores),
                    N_UNITS,
                    base,
                    base + SRC_BYTES,
                    ctr,
                    pv.x | (pv.y << 16),
                    int(dn.mesh_id),
                    int(dn.chip_id),
                ]
                for x, y in cores:
                    v = virt(x, y)
                    args.append(v.x | (v.y << 16))
                args += list(ttnn.setup_fabric_connection(m, sn, dn, link_ids[l], prog, core))
                rt[core.x][core.y] = args
            kern = ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "stream_sender.cpp"),
                core_ranges=pcrs,
                compile_time_args=[sc, PIECE, P, NH],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
            )
        else:
            for core in ports:
                rt[core.x][core.y] = [ctr]
            kern = ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "stream_recv.cpp"),
                core_ranges=pcrs,
                compile_time_args=[],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
            )
        prog.kernels = [kern]
        md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c), ttnn.MeshCoordinate(0, c))] = prog
    return md


def check(m, scratch):
    got = [
        ttnn.to_torch(t).view(torch.int32).reshape(GX * GY, SHARD // 4)
        if ttnn.to_torch(t).dtype != torch.int32
        else ttnn.to_torch(t).reshape(GX * GY, SHARD // 4)
        for t in ttnn.get_device_tensors(scratch)
    ]
    pw = piece_words()
    bad = 0
    for dev in (1, 2):
        for l in range(L):
            for x, y in served(l):
                sh = got[dev][y * GX + x]
                for u in range(N_UNITS):
                    s = SRC_BYTES // 4 + u * PIECE // 4
                    bad += int((sh[s : s + PIECE // 4] != pw).sum())
    return bad


def run_scheme(mesh, scheme):
    m = mesh
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    ports = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(PORT_X, 0), ttnn.CoreCoord(PORT_X, L - 1))])
    sem = ttnn.create_global_semaphore(m, ports, 0)
    scratch = make_scratch(m)
    ttnn.synchronize_device(m)
    desc = build(m, scratch, sem, scheme, payload)
    ttnn.generic_op([scratch], desc)
    ttnn.synchronize_device(m)
    bad = check(m, scratch)
    assert bad == 0, f"{scheme}: {bad} words wrong"
    out = HERE / "results" / f"stream_{scheme}_u{N_UNITS}_nh{NH}_tp{os.environ.get('FP_TILE_PKT', '12288')}.json"
    doc = ccl_perf.run(
        m,
        lambda: ttnn.generic_op([scratch], desc),
        experiments=ccl_perf.CHECK_EXPERIMENTS,
        out_path=out,
        label=f"stream {scheme}",
    )
    bytes_per_link = N_UNITS * 55 * PIECE
    s = ccl_perf.summarize(doc) if "summary" not in doc else doc["summary"]
    print(
        f"FP_RESULT scheme={scheme} payload={payload} bytes/link={bytes_per_link} summary={json.dumps(s, default=str)[:1500]}"
    )


def main():
    cache = FabricMeshCache()
    m = cache.get(ttnn.FabricConfig.FABRIC_2D, (1, 4), trace_region_size=ccl_perf.TRACE_REGION_SIZE)
    try:
        for sch in SCHEMES:
            run_scheme(m, sch)
    finally:
        cache.close()
