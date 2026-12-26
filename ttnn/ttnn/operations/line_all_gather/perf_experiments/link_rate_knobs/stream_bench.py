# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""link_rate_knobs bare one-hop stream: every chip of the (1, 4) line sends num_pkts packets of pkt_bytes to its
neighbour on each active link (fwd only or both directions), from L1, landing in the neighbour port core's L1 or in a
DRAM tensor. Placement, links and arrival counters come from the op copy's Plan (same cores as the op)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
GROUP = 4
LAND_PAGES = 64


class StreamBench:
    def __init__(self, plan):
        self.plan = plan
        mesh = plan.mesh_device
        self.mesh = mesh
        port_cores = sorted({(c.x, c.y) for ch in plan.chips.values() for c in ch["ports"].values()})
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in port_cores])
        self.max_pkt = 14336
        w = self.max_pkt // 4
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, (GROUP, w), ttnn.ShardOrientation.ROW_MAJOR),
        )
        import torch  # local: no global torch import under ttnn/

        self.l1_land = ttnn.from_torch(
            torch.zeros((GROUP * len(port_cores), w), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.dram_land = {}

    def _dram(self, pkt):
        if pkt not in self.dram_land:
            self.dram_land[pkt] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([LAND_PAGES, pkt // 4]),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        return self.dram_land[pkt]

    def build(self, pkt, num_pkts, links, dirs, land):
        plan, mesh = self.plan, self.mesh
        node = lambda coord: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
        virt = lambda c: mesh.worker_core_from_logical_core(c)
        land_t = self._dram(pkt) if land == "dram" else self.l1_land
        land_addr = int(land_t.buffer_address())
        acc_ct = list(ttnn.TensorAccessorArgs(self._dram(pkt)).get_compile_time_args())
        ct = [pkt, GROUP, 1 if land == "dram" else 0, LAND_PAGES] + acc_ct
        directions = ("fwd",) if dirs == "one" else ("fwd", "bwd")
        mesh_desc = ttnn.MeshProgramDescriptor()
        for coord, ch in plan.chips.items():
            program = ttnn.ProgramDescriptor()
            tx_rt, rx_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_cores, rx_cores = [], []
            for d in directions:
                peer = ch["next"] if d == "fwd" else ch["prev"]
                up = ch["prev"] if d == "fwd" else ch["next"]
                for l in range(links):
                    core = ch["ports"][(d, l)]
                    if peer is not None:
                        pc = virt(plan.chips[peer]["ports"][(d, l)])
                        pn = node(peer)
                        args = [num_pkts, pc.x, pc.y, land_addr, plan.arrival_addr, int(pn.mesh_id), int(pn.chip_id)]
                        args += list(
                            ttnn.setup_fabric_connection(mesh, node(coord), pn, ch[f"{d}_links"][l], program, core)
                        )
                        tx_rt[core.x][core.y] = args
                        tx_cores.append(core)
                    if up is not None:
                        rx_rt[core.x][core.y] = [plan.arrival_addr, 1]
                        rx_cores.append(core)
            crs = lambda cs: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
            kernels = []
            if tx_cores:
                program.cbs = [
                    ttnn.CBDescriptor(
                        total_size=GROUP * pkt,
                        core_ranges=crs(tx_cores),
                        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, pkt)],
                    )
                ]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KDIR / "stream_tx.cpp"),
                        core_ranges=crs(tx_cores),
                        compile_time_args=ct,
                        runtime_args=tx_rt,
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_1_default
                        ),
                    )
                )
            if rx_cores:
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KDIR / "stream_rx.cpp"),
                        core_ranges=crs(rx_cores),
                        compile_time_args=[],
                        runtime_args=rx_rt,
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_0_default
                        ),
                    )
                )
            program.kernels = kernels
            key = f"lrk_stream|{pkt}|{num_pkts}|{links}|{dirs}|{land}|{coord}|{land_addr}"
            program.custom_program_hash = int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], "little") >> 1
            r, c = coord
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
        io = [self.l1_land, land_t] if land == "dram" else [self.l1_land]
        return lambda: ttnn.generic_op(io, mesh_desc)
