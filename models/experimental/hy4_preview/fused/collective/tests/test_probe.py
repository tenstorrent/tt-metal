# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the mesh the model opens tells Python about its fabric: payload, links, forwarding directions, the worker
grid, where global semaphores land. Runs on the mock Galaxy and on the board; asserts nothing beyond what the
collective relies on, and logs the rest (lines start with HY4_MK1)."""

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.tt import prefill_bridge as pb

GALAXY_MESH = (8, 4)

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(pb.device_params(), GALAXY_MESH)], indirect=True, ids=["8x4-torus"]
)


@galaxy
def test_probe_fabric(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    grid = mesh_device.compute_with_storage_grid_size()
    logger.info(
        f"HY4_COLLECTIVE probe mesh {rows}x{cols} grid {grid.x}x{grid.y} "
        f"max_payload {ttnn.get_tt_fabric_max_payload_size_bytes()} header {ttnn.get_tt_fabric_packet_header_size_bytes()}"
    )
    node = lambda r, c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
    src = node(0, 0)
    logger.info(
        f"HY4_COLLECTIVE probe node(0,0) = mesh {src.mesh_id} chip {src.chip_id}; node(1,0) chip {node(1, 0).chip_id}"
    )
    for r, c in [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (7, 0), (1, 1), (4, 2)]:
        dst = node(r, c)
        direction = ttnn.get_eth_forwarding_direction(src, dst)
        links = ttnn.get_forwarding_link_indices(mesh_device, src, dst)
        logger.info(
            f"HY4_COLLECTIVE probe (0,0)->({r},{c}) chip {dst.chip_id}: direction {direction} links {list(links)}"
        )
    for xy in [(0, 0), (1, 0), (0, 1), (5, 3)]:
        v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*xy))
        logger.info(f"HY4_COLLECTIVE probe logical core {xy} -> noc ({v.x},{v.y})")
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))])
    for kind in (ttnn.BufferType.L1_SMALL, ttnn.BufferType.L1):
        sem = ttnn.create_global_semaphore(mesh_device, cores, 0, kind)
        logger.info(
            f"HY4_COLLECTIVE probe global semaphore in {kind}: address {ttnn.get_global_semaphore_address(sem):#x}"
        )
    for kind in (ttnn.BufferType.L1_SMALL, ttnn.BufferType.L1):
        view = ttnn.get_memory_view(mesh_device, kind)
        logger.info(
            f"HY4_COLLECTIVE probe {kind}: per bank {view.total_bytes_per_bank} allocated {view.total_bytes_allocated_per_bank}"
        )


@galaxy
def test_probe_links(mesh_device):
    """The fabric LINKS between neighbours, from the host only (no program runs, no fabric traffic): the link
    indices ttnn lists for a row neighbour and a column neighbour, the runtime arguments of a connection on each
    (their head names the ethernet core's NoC coordinates and the channel), and whether ONE routing-plane connection
    manager takes two connections in one direction (tt_metal/fabric/fabric.cpp refuses: "Multiple ethernet cores in
    the same direction are not currently supported")."""
    node = lambda r, c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
    src = node(0, 0)
    core = ttnn.CoreCoord(6, 8)
    for name, (r, c) in (("row neighbour (0, 1)", (0, 1)), ("column neighbour (1, 0)", (1, 0))):
        dst = node(r, c)
        links = list(ttnn.get_forwarding_link_indices(mesh_device, src, dst))
        logger.info(
            f"HY4_COLLECTIVE links (0,0) -> {name}: direction {ttnn.get_eth_forwarding_direction(src, dst)}, link indices {links}"
        )
        for link in links:
            desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            args = list(ttnn.setup_fabric_connection(mesh_device, src, dst, link, desc, core))
            logger.info(
                f"HY4_COLLECTIVE links (0,0) -> {name} link {link}: connection args {[hex(a) for a in args[:8]]} "
                f"({len(args)} words, {len(desc.semaphores)} semaphores)"
            )
    dst = node(0, 1)
    try:
        desc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source="models/experimental/hy4_preview/fused/collective/kernels/collective_sender.cpp",
                    core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                )
            ],
            semaphores=[],
            cbs=[],
        )
        args = ttnn.setup_routing_plane_connection(mesh_device, src, [dst, dst], [0, 1], desc, 0, core)
        logger.info(
            f"HY4_COLLECTIVE links: ONE manager took links 0 and 1 to the same neighbour: {len(list(args))} words"
        )
    except Exception as e:  # (the expected outcome on this build)
        logger.info(
            f"HY4_COLLECTIVE links: one manager with links [0, 1] to one neighbour is REFUSED: {str(e).splitlines()[0][:200]}"
        )
