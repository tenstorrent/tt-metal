"""Build graduate/matmul_reduce_scatter_program_descriptor.py = the real op's descriptor + the far-port NoC swap only
(no experiment knobs), and graduate/far_port_noc.patch (diff against the real op). usage: python3 make_grad.py"""
import difflib
from pathlib import Path

here = Path(__file__).parent
real = here.parents[2] / "matmul_reduce_scatter_program_descriptor.py"
s = real.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new, 1)


rep(
    """PORT_ROWS = "top"
""",
    """PORT_ROWS = "top"
# Port NoCs (Perf 1, transport_link_rate). The ports sit in the strip column at the east edge; NoC1 (the sender's
# NoC) routes -Y then -X, so every port's fabric writes turn west in the Ethernet row and the ports whose link's
# Ethernet core is in the west half share those segments with every other port (the bare 1x4 line all-gather: 20.6
# GB/s per link stacked vs 32.4 under the Ethernet cores). "far": a port whose link's Ethernet core is horizontally
# closer eastward (NoC0, +X, wrapping) than westward runs its sender on NoC0 and its reader on NoC1, so its writes
# travel its own row instead (bare: 30.8 GB/s per link, the strip kept). "noc1": every sender on NoC1 (pre-Perf 1).
PORT_NOC = "far"
""",
)
rep(
    """# "round_tiles", "async_mcast", "d_stage", "port_read_depth", "stage_batch", "flush_group", "port_rows",
""",
    """# "round_tiles", "async_mcast", "d_stage", "port_read_depth", "stage_batch", "flush_group", "port_rows", "port_noc",
""",
)

helper = '''# ---------------------------------------------------------------------------------------------------------------
# Port NoCs: where each link's Ethernet core is (PORT_NOC)
# ---------------------------------------------------------------------------------------------------------------

_PROBE_SOURCE = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"

// Report where this connection's router (Ethernet core) sits: build the connection (without opening it) and write
// the router's NoC coordinates into my L1 slot.
void kernel_main() {
    size_t a = 0;
    const uint32_t slot = get_arg_val<uint32_t>(a++);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
    p[0] = conn.edm_noc_x;
    p[1] = conn.edm_noc_y;
}
"""
# Blackhole with NoC translation: Ethernet core i (i-th non-harvested entry of the SoC descriptor's eth list) has
# translated coordinate (20 + i, 25); Tensix columns are compacted around harvested ones (fabric_all_gather example).
_BH_ETH_TRANSLATED_X0 = 20
_SWAP_CACHE = {}


def _soc(mesh):
    import yaml  # host-side only

    root = os.environ.get("TT_METAL_HOME", os.getcwd())
    arch = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
        str(mesh.arch()).split(".")[-1]
    ]
    return yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch)))


def _chip_maps(mesh, soc, desc, coord):
    """(physical eth list, translated?, translated->physical Tensix x) of the chip at `coord`."""
    node = _node(mesh, coord)
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh, int(node.mesh_id), int(node.chip_id)))
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
    cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
    for chip, u in desc.get("chip_unique_ids", {}).items():
        if int(u) != uid:
            continue
        h = desc.get("harvesting", {}).get(chip, {})
        emask, tmask = int(h.get("eth_harvesting_mask", 0)), int(h.get("harvest_mask", 0))
        translated = bool(h.get("noc_translation", False))
        live = [x for i, x in enumerate(cols) if not (tmask >> i) & 1]
        t2p = {cols[k]: px for k, px in enumerate(live)} if translated else {}
        return [e for i, e in enumerate(arch_eth) if not (emask >> i) & 1], translated, t2p
    return None, False, {}


def _probe_eth(mesh, conns, gx, gy):
    """{(coord, peer, link): (noc_x, noc_y)} of each connection's Ethernet core: one probe program per chip, one
    core per connection (the first cores of the bottom row)."""
    import torch  # host-side only

    k_max = max(len(v) for v in conns.values())
    cores = [ttnn.CoreCoord(x, gy - 1) for x in range(k_max)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_set, (1, 8), ttnn.ShardOrientation.ROW_MAJOR),
    )
    slots = ttnn.from_torch(
        torch.zeros((k_max, 8), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    slot_addr = int(slots.buffer_address())
    mesh_desc = ttnn.MeshProgramDescriptor()
    for (r, c), lst in conns.items():
        program = ttnn.ProgramDescriptor()
        rt = ttnn.RuntimeArgs()
        for i, (peer, link) in enumerate(lst):
            rt[cores[i].x][cores[i].y] = [slot_addr] + list(
                ttnn.setup_fabric_connection(mesh, _node(mesh, (r, c)), _node(mesh, peer), link, program, cores[i])
            )
        program.kernels = [
            ttnn.KernelDescriptor(
                kernel_source=_PROBE_SOURCE,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[i], cores[i]) for i in range(len(lst))]),
                compile_time_args=[],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0),
            )
        ]
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    ttnn.generic_op([slots, slots], mesh_desc)
    ttnn.synchronize_device(mesh)
    cols = tuple(mesh.shape)[1]
    per_dev = [ttnn.to_torch(t).reshape(k_max, 8) for t in ttnn.get_device_tensors(slots)]
    return {
        ((r, c), peer, link): (int(per_dev[r * cols + c][i, 0]), int(per_dev[r * cols + c][i, 1]))
        for (r, c), lst in conns.items()
        for i, (peer, link) in enumerate(lst)
    }


def _swapped_ports(mesh, plan, L, cluster_axis, schedule):
    """{(coord, d, l)}: the ports that run reader NoC1 / sender NoC0 (PORT_NOC). Probed once per mesh and layout."""
    if _PLAN_OVERRIDES.get("port_noc", PORT_NOC) != "far":
        return frozenset()
    key = (id(mesh), plan.gx, plan.gy, L, cluster_axis, schedule, _port_rows())
    if key in _SWAP_CACHE:
        return _SWAP_CACHE[key][1]
    hops = []  # (coord, d, peer, link id, l)
    for grp in _group_coords(mesh, cluster_axis):
        G = len(grp)
        for p, coord in enumerate(grp):
            for d in (FWD, BWD):
                q = p + 1 if d == FWD else p - 1
                if schedule == RING:
                    q %= G
                elif not 0 <= q < G:
                    continue
                ids = ttnn.get_forwarding_link_indices(mesh, _node(mesh, coord), _node(mesh, grp[q]))
                hops += [(coord, d, grp[q], ids[l], l) for l in range(min(L, len(ids)))]
    conns = {}
    for coord, _, peer, link, _ in hops:
        conns.setdefault(coord, []).append((peer, link))
    eth = _probe_eth(mesh, conns, plan.gx, plan.gy)
    soc = _soc(mesh)
    desc = __import__("yaml").safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    nx = int(soc["grid"]["x_size"])
    swapped = set()
    for coord, d, peer, link, l in hops:
        eth_list, translated, t2p = _chip_maps(mesh, soc, desc, coord)
        ex, _ = eth[(coord, peer, link)]
        if translated and eth_list is not None and ex >= _BH_ETH_TRANSLATED_X0:
            ex = eth_list[ex - _BH_ETH_TRANSLATED_X0][0]
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*_port_cell(plan, L, d, l)))
        px = t2p.get(v.x, v.x)
        if (ex - px) % nx < (px - ex) % nx:  # NoC0 (+X) reaches the Ethernet column in fewer hops than NoC1 (-X)
            swapped.add((coord, d, l))
    _SWAP_CACHE[key] = (mesh, frozenset(swapped))
    return _SWAP_CACHE[key][1]


def create_mesh_program_descriptor(
'''
rep(
    """def create_mesh_program_descriptor(
""",
    helper,
)
rep(
    """    arr_fwd_sem, arr_bwd_sem, ready_sem = _semaphores(mesh, plan, L)
""",
    """    swapped = _swapped_ports(mesh, plan, L, cluster_axis, schedule)
    arr_fwd_sem, arr_bwd_sem, ready_sem = _semaphores(mesh, plan, L)
""",
)
rep(
    """                *ablate,
                _zones(),
            )
        )""",
    """                *ablate,
                _zones(),
                sorted((d, l) for (c, d, l) in swapped if c == coord),
            )
        )""",
)
rep(
    """        pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        port_cells = []
""",
    """        pr_rt, ps_rt = {}, {}  # cell -> args; one RuntimeArgs per port kernel group (PORT_NOC) below
        port_cells, swapped_cells = [], []
""",
)
rep(
    """                port_cells.append(cell)
""",
    """                port_cells.append(cell)
                if (coord, d, l) in swapped:
                    swapped_cells.append(cell)
""",
)
rep("""                pr_rt[cell[0]][cell[1]] = [""", """                pr_rt[cell] = [""")
rep("""                ps_rt[cell[0]][cell[1]] = ps_args""", """                ps_rt[cell] = ps_args""")
i0 = s.index(
    """            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_reader.cpp"),"""
)
i1 = s.index(
    """        program.cbs = cbs
        program.kernels = kernels"""
)
s = (
    s[:i0]
    + """            # PORT_NOC: the swapped ports' kernels are a second group with the NoCs exchanged
            for cells, r_noc, s_noc in (
                ([c for c in port_cells if c not in swapped_cells], ttnn.NOC.NOC_0, ttnn.NOC.NOC_1),
                (swapped_cells, ttnn.NOC.NOC_1, ttnn.NOC.NOC_0),
            ):
                if not cells:
                    continue
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cells]).merge(
                    ttnn.CoreRangeSet([])
                )
                prt, srt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for c in cells:
                    prt[c[0]][c[1]] = pr_rt[c]
                    srt[c[0]][c[1]] = ps_rt[c]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_reader.cpp"),
                        core_ranges=crs,
                        defines=[("MRS_ZONES", "1")] if _zones() else [],
                        compile_time_args=port_reader_ct,
                        runtime_args=prt,
                        common_runtime_args=[slots_addr, mbox_addr, *piece_words],
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_1, noc=r_noc
                        ),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
                        core_ranges=crs,
                        defines=[("MRS_ZONES", "1")] if _zones() else [],
                        compile_time_args=port_sender_ct,
                        runtime_args=srt,
                        common_runtime_args=list(piece_words),
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_0, noc=s_noc
                        ),
                    )
                )
"""
    + s[i1:]
)
out = here / "matmul_reduce_scatter_program_descriptor.py"
out.write_text(s)
rel = "ttnn/ttnn/operations/matmul_reduce_scatter/matmul_reduce_scatter_program_descriptor.py"
patch = difflib.unified_diff(real.read_text().splitlines(True), s.splitlines(True), "a/" + rel, "b/" + rel)
(here / "far_port_noc.patch").write_text("".join(patch))
print("wrote", out, here / "far_port_noc.patch")
