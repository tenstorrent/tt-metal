# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bare link rate on this box, before touching the op (perf idea transport_link_rate).

A 1x4 line all-gather per mesh row of the 2x4 LoudBox (the fabric_all_gather example at 1739c78a867, copied to
agbench/), FABRIC_2D (the Linear stand-in's config), 2 links. Per-chip shard 640x1792 bf16 (2.29 MB = one
matmul_reduce_scatter block of the focus case): the busiest hop carries 3 shards over 2 links = 3.44 MB per link,
the same bytes the op's end chip sends per link. Placement:
  auto  - each port the worker nearest (NoC1 hops) its link's Ethernet core (the example's rule-6 placement)
  strip - the op's PORT_ROWS="top" placement: logical column gx-1, fwd links rows [0, L), bwd rows [L, 2L)
Payload (router max, fabric-wide) from BL_PAYLOAD: 12288 = 6-tile packets (the op's), 14336 = 7-tile packets.

    BL_PAYLOAD=12288 scripts/run_safe_pytest.sh --run-all <this file> -s
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import statistics

import pytest
import torch
import ttnn

from ttnn.operations.matmul_reduce_scatter.perf_experiments.transport_link_rate.agbench import (
    build_groups,
    fabric_all_gather,
)
from ttnn.operations.matmul_reduce_scatter.perf_experiments.transport_link_rate.agbench import (
    program_descriptor_with_inline_kernels as agpd,
)

_KEY = "DEVICE KERNEL DURATION [ns]"
PAYLOAD = int(os.environ.get("BL_PAYLOAD", "14400"))
H, W = (int(v) for v in os.environ.get("BL_SHAPE", "640,1792").split(","))
TRIALS = int(os.environ.get("BL_TRIALS", "3"))
PLACEMENTS = os.environ.get("BL_PLACEMENTS", "auto,strip").split(",")
LINKS = int(os.environ.get("BL_LINKS", "2"))


def _router(payload):
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = payload
    return cfg


def _per_chip_ns(mesh_device):
    ttnn.ReadDeviceProfiler(mesh_device)
    out = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        ns = [
            float(p.program_analyses_results[_KEY].duration)
            for p in programs
            if _KEY in (p.program_analyses_results or {})
        ]
        if ns:
            out.append(sum(ns) / len(ns))
    return out


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D,
            "fabric_router_config": _router(PAYLOAD),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        }
    ],
    ids=[f"fabric_2d_payload{PAYLOAD}"],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["mesh2x4"], indirect=True)
def test_bare_link(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    grid = mesh_device.compute_with_storage_grid_size()
    gx = int(grid.x)
    torch.manual_seed(0)
    host = torch.randn((rows, cols, H, W), dtype=torch.bfloat16)
    inp = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(rows, cols)),
    )
    shard_bytes = (H // 32) * (W // 32) * 2048
    groups = [sorted(g) for g in build_groups((rows, cols), 1)]
    strip = {}
    for l in range(LINKS):
        strip[(0, "fwd", l)] = ttnn.CoreCoord(gx - 1, l)
        strip[(0, "bwd", l)] = ttnn.CoreCoord(gx - 1, LINKS + l)
    # hybrid: per chip, the link whose Ethernet core is in the near half (physical col >= 8, NoC1 from the strip)
    # keeps its strip cell, the far one goes under its Ethernet core (the auto cell)
    auto_chips, _ = agpd.plan(
        mesh_device, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=LINKS, placement="auto"
    )
    hybrid = {}
    for coord, ch in auto_chips.items():
        hybrid[coord] = {}
        for key, core in ch["ports"].items():
            ecol = ch.get("eth_cols", {}).get(key)
            near = ecol is None or ecol >= 8
            hybrid[coord][key] = strip[key] if near else core
    far = {coord: {k for k in ch["ports"] if ch.get("eth_cols", {}).get(k, 99) < 8} for coord, ch in auto_chips.items()}
    for pl in PLACEMENTS:
        # strip_far0: the strip, with the far link's port on swapped NoCs (sender NoC0, reader NoC1)
        # strip_all0: the strip, every port on swapped NoCs
        agpd.NOC_SWAP.clear()
        if pl == "strip_far0":
            agpd.NOC_SWAP.update(far)
        if pl == "strip_all0":
            agpd.NOC_SWAP.update({coord: set(ch["ports"]) for coord, ch in auto_chips.items()})
        placement = {"auto": "auto", "strip": strip, "hybrid": hybrid, "strip_far0": strip, "strip_all0": strip}[pl]
        kw = dict(cluster_axis=1, topology=ttnn.Topology.Linear, num_links=LINKS, placement=placement)
        out = fabric_all_gather(inp, **kw)
        ttnn.synchronize_device(mesh_device)
        dev = ttnn.get_device_tensors(out)
        for grp in groups:
            expected = torch.cat([host[r, c].reshape(1, 1, H, W) for r, c in grp], dim=0)
            for r, c in grp:
                got = ttnn.to_torch(dev[r * cols + c])
                assert torch.equal(got.reshape(expected.shape), expected), f"{pl}: chip ({r},{c}) wrong"
        chips, _ = agpd.plan(
            mesh_device, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=LINKS, placement=placement
        )
        for coord in sorted(chips):
            ports = {k: (v.x, v.y) for k, v in chips[coord]["ports"].items()}
            phys = {
                k: (lambda w: (w.x, w.y))(mesh_device.worker_core_from_logical_core(v))
                for k, v in chips[coord]["ports"].items()
            }
            print(
                f"BARE_LINK placement={pl} chip={coord} ports(logical)={ports} virt={phys} eth_cols={chips[coord].get('eth_cols')}"
            )
        samples = []
        for _ in range(TRIALS):
            ttnn.ReadDeviceProfiler(mesh_device)
            fabric_all_gather(inp, output=out, **kw)
            per = _per_chip_ns(mesh_device)
            samples.append((min(per), max(per)))
        fast = statistics.median(s[0] for s in samples)
        slow = statistics.median(s[1] for s in samples)
        per_link = 3 * shard_bytes / (LINKS * slow)
        print(
            f"BARE_LINK payload={PAYLOAD} run_pages={os.environ.get('AGB_RUN_PAGES', 'max')} placement={pl} links={LINKS} shard={H}x{W} fastest={fast / 1e3:.2f}us "
            f"slowest={slow / 1e3:.2f}us busiest-link {per_link:.1f} GB/s (3 shards / links / slowest) "
            f"samples={[(round(a / 1e3, 1), round(b / 1e3, 1)) for a, b in samples]}"
        )
        del out


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D,
            "fabric_router_config": _router(PAYLOAD),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        }
    ],
    ids=[f"fabric_2d_payload{PAYLOAD}"],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["mesh2x4"], indirect=True)
def test_channel_map(mesh_device):
    """setup_fabric_connection's first arg (the Ethernet channel) vs the probed Ethernet core: is the channel the
    index into the arch SoC descriptor's eth list (physical coordinates)?"""
    import yaml

    arch_eth = [
        tuple(int(v) for v in e.split("-"))
        for e in yaml.safe_load(open("tt_metal/soc_descriptors/blackhole_140_arch.yaml"))["eth"]
    ]
    chips, _ = agpd.plan(mesh_device, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=2, placement="auto")
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    ok = True
    for coord, ch in sorted(chips.items()):
        rg = ch["rings"][0]
        for d, peer in (("fwd", rg["next"]), ("bwd", rg["prev"])):
            if peer is None or not rg.get(f"{d}_links"):
                continue
            for l, link in enumerate(rg[f"{d}_links"]):
                prog = ttnn.ProgramDescriptor()
                args = list(
                    ttnn.setup_fabric_connection(mesh_device, node(coord), node(peer), link, prog, ttnn.CoreCoord(0, 0))
                )
                chan = args[0]
                probed_col = ch["eth_cols"][(0, d, l)]
                mapped = arch_eth[chan][0]
                ok &= mapped == probed_col
                print(
                    f"CHANMAP chip={coord} {d} link={link} channel={chan} arch_eth[ch]={arch_eth[chan]} probed_col={probed_col} {'OK' if mapped == probed_col else 'MISMATCH'}"
                )
    print(f"CHANMAP all_match={ok}")
