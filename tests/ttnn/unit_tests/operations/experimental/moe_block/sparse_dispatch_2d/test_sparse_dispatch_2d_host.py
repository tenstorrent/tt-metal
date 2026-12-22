# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host tests for sparse_dispatch_2d wiring and port placement.

pytest tests/ttnn/unit_tests/operations/experimental/moe_block/sparse_dispatch_2d/test_sparse_dispatch_2d_host.py
"""

import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import yaml

import ttnn

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

MESHES = [(1, 2), (1, 4), (2, 2), (2, 4), (4, 2), (3, 5), (4, 4), (8, 4), (4, 8), (8, 1)]
WRAPS = list(itertools.product((False, True), repeat=2))
OPP = {"X+": "X-", "X-": "X+", "Y+": "Y-", "Y-": "Y+"}


def _cases():
    for (R, C), (tx, ty), L in itertools.product(MESHES, WRAPS, (1, 2)):
        yield R, C, tx, ty, L
    # Long lines stress the straight stream. A 16-chip ring table would exceed device local memory.
    for links in (1, 2):
        yield 2, 16, False, False, links
        yield 16, 2, False, False, links


def test_streams_land_in_inputs():
    """Every stream a port sends ends in an input ring of the port it names at the neighbour, and every input ring is
    fed by exactly one stream: the END protocol needs each ring's sender to exist and be unique."""
    for R, C, tx, ty, L in _cases():
        plan = moe_block_utils.mesh_plan_uniform(R, C, tx, ty, L)
        w = moe_block_utils.sparse_dispatch_2d_wiring(R, C, tx, ty, L)
        fed = {}
        for chip, ports in w.items():
            assert set(ports) == set(plan[chip]), (R, C, chip)
            for d, (ring_mask, streams) in ports.items():
                assert len(streams) == 3
                # A terminal link has a delivery fence but no synthetic END stream.
                assert ring_mask & ~7 == 0
                peer = tuple(plan[chip][d]["peer"])
                # Each outgoing link must have a matching incoming delivery fence.
                reverse = plan[peer][OPP[d]]
                assert tuple(reverse["peer"]) == chip and len(reverse["links"]) == len(plan[chip][d]["links"]) == L
                other = "Y" if d[0] == "X" else "X"
                turn_ring = 1 if d[1] == "+" else 2
                expected = [(d, 0), (other + "+", turn_ring), (other + "-", turn_ring)]
                for s, (on, target, ring) in enumerate(streams):
                    assert (target, ring) == expected[s]
                    assert on == int(target in plan[peer])
                    if not on:
                        continue
                    key = (peer, target, ring)
                    assert key not in fed, (R, C, key)
                    fed[key] = (chip, d)
        for chip, ports in w.items():
            for d, (ring_mask, _) in ports.items():
                for k in range(3):
                    assert bool((ring_mask >> k) & 1) == ((chip, d, k) in fed), (R, C, tx, ty, chip, d, k)


def test_ring_table_limit(expect_error):
    # A line uses no table. The same 12-chip axis as a ring would need 8 KiB.
    for rows, cols in ((2, 12), (12, 2)):
        with expect_error(RuntimeError, "chips per ring"):
            moe_block_utils.sparse_dispatch_2d_wiring(rows, cols, True, True, 1)


def _build_mock_dispatch():
    from .test_sparse_dispatch_2d import CHUNK, _arena, _resources

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ttnn.FabricReliabilityMode.RELAXED_INIT)
    with ttnn.create_mesh_device(mesh_shape=ttnn.MeshShape(8, 4)) as mesh:
        resources = _resources(mesh, 6144, CHUNK)
        rows = CHUNK // 32
        x = ttnn.empty((1, 1, rows, 6144), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        route = ttnn.empty((1, 1, 1, rows * 2), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        # The program factory rejects any port that overlaps the codec workers, before kernel execution.
        ttnn.experimental.moe_block.sparse_dispatch_2d(x, route, resources, arena=_arena(mesh, 640))
        resources.release()


def test_harvested_ports_avoid_codec_workers(tmp_path, monkeypatch, pytestconfig):
    descriptors = pytestconfig.rootpath / "tt_metal/third_party/tt-cluster-descriptors/blackhole"
    galaxy = descriptors / "bh_galaxy_torus_xy_cluster_desc/bh_x32_torus_xy_cluster_desc.yaml"
    cluster = yaml.safe_load(galaxy.read_text())
    # On chip (7, 1) these masks put the second X+ port on worker (9, 1) without the exclusion.
    cluster["harvesting"][28].update(harvest_mask=0x200, eth_harvesting_mask=0x110)
    mock = tmp_path / "galaxy.yaml"
    mock.write_text(yaml.safe_dump(cluster))
    # Metal reads the cluster descriptor once per process.
    monkeypatch.setenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(mock))
    monkeypatch.delenv("TT_MESH_GRAPH_DESC_PATH", raising=False)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        pool.submit(_build_mock_dispatch).result()
