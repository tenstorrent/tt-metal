# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the Galaxy data-parallel launcher (demo/galaxy_dp.py): the 2 x 2 rings found from the chips'
Ethernet links, the host core shares and each replica's environment. No device is opened."""

import itertools
import sys
import types

from models.demos.gpt_oss.demo import galaxy_dp


def grid_links(rows, cols, links=2, extra=None):
    """{chip: {neighbour: links}} of a rows x cols chip grid (chip r * cols + c), `links` per edge; extra: {(a, b): n}
    overrides the links of edge a - b."""
    out = {r * cols + c: {} for r in range(rows) for c in range(cols)}
    for r, c in itertools.product(range(rows), range(cols)):
        a = r * cols + c
        for b in ([a + 1] if c + 1 < cols else []) + ([a + cols] if r + 1 < rows else []):
            n = (extra or {}).get((a, b), (extra or {}).get((b, a), links))
            out[a][b] = out[b][a] = n
    return out


def is_ring(links, ring):
    """The 4 chips form a 4-cycle of 2-link edges."""
    return any(
        all(links[x].get(y) == galaxy_dp.RING_LINKS for x, y in zip(p, p[1:] + p[:1]))
        for p in ([ring[0], *q] for q in itertools.permutations(ring[1:]))
    )


class _Descriptor:
    """The tt_umd cluster descriptor calls chip_links / chip_bdfs make."""

    def __init__(self, links, bdfs=None):
        self.links, self.bdfs = links, bdfs or {}

    def get_ethernet_connections(self):
        # {chip: {channel: (remote chip, remote channel)}}, one channel per link
        conns = {}
        for a, nbrs in self.links.items():
            ch = 0
            for b, n in nbrs.items():
                for _ in range(n):
                    conns.setdefault(a, {})[ch] = (b, ch)
                    ch += 1
        return conns

    def get_all_chips(self):
        return set(self.links)

    def get_chip_pci_bdfs(self):
        return self.bdfs


def test_galaxy_grid_tiles_into_8_rings():
    links = grid_links(4, 8)
    rings = galaxy_dp.find_rings(links)
    assert len(rings) == 8
    assert sorted(c for r in rings for c in r) == list(range(32))
    assert all(is_ring(links, r) for r in rings)
    assert rings == sorted(rings, key=lambda r: r[0]) and all(r == sorted(r) for r in rings)


def test_a_row_of_chips_is_not_a_ring():
    assert galaxy_dp.find_rings(grid_links(1, 4)) == []


def test_rings_avoid_4_link_pairs():
    # 2 x 4: the only cover is {0, 1, 4, 5} + {2, 3, 6, 7}; a 4-link 1 - 5 removes its first ring, so there is none
    assert galaxy_dp.find_rings(grid_links(2, 4)) == [[0, 1, 4, 5], [2, 3, 6, 7]]
    assert galaxy_dp.find_rings(grid_links(2, 4, extra={(1, 5): 4})) == []
    # 4 x 4 with a 4-link 1 - 2: the cover found uses only 2-link edges
    links = grid_links(4, 4, extra={(1, 2): 4})
    rings = galaxy_dp.find_rings(links)
    assert len(rings) == 4 and all(is_ring(links, r) for r in rings)


def test_chip_links_counts_links_from_the_descriptor():
    links = grid_links(2, 2, extra={(0, 1): 4})
    links[4] = {}  # a chip with no links
    assert galaxy_dp.chip_links(_Descriptor(links)) == links


def test_cpu_shares(expect_error):
    shares = galaxy_dp.cpu_shares(8, cpus=range(64, 0, -1))
    assert shares == [list(range(1 + 8 * i, 9 + 8 * i)) for i in range(8)]
    assert galaxy_dp.cpu_shares(3, cpus=range(8)) == [[0, 1], [2, 3], [4, 5]]
    with expect_error(ValueError, "4 cores for 8 replicas"):
        galaxy_dp.cpu_shares(8, cpus=range(4))


def test_replica_env_selects_the_ring_by_pci_address():
    # the chip ids (BDF order) are not the /dev/tenstorrent positions TT_VISIBLE_DEVICES integers select: the replica
    # names its chips by PCI address
    bdfs = galaxy_dp.chip_bdfs(_Descriptor({}, {c: f"0000:{0xC1 - c:02x}:00.0" for c in range(8)}))
    base = {"PATH": "/bin", "TT_VISIBLE_DEVICES": "0,1,2,3"}
    env = galaxy_dp.replica_env([4, 5, 6, 7], [8, 9, 10, 11], bdfs, base_env=base, tt_metal_home="/tt")
    assert env["TT_VISIBLE_DEVICES"] == "0000:bd:00.0,0000:bc:00.0,0000:bb:00.0,0000:ba:00.0"
    assert env["TT_MESH_GRAPH_DESC_PATH"] == f"/tt/{galaxy_dp.MESH_GRAPH_DESCRIPTOR}"
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "4"
    assert env["GPT_OSS_RELEASE_DEFAULTS"] == "1"  # (a QuietBox 2's release settings, as on a P300_X2 cluster)
    assert env["PATH"] == "/bin" and base["TT_VISIBLE_DEVICES"] == "0,1,2,3"  # (the base environment is not changed)
    off = galaxy_dp.replica_env([4, 5, 6, 7], [8], bdfs, base_env={"GPT_OSS_RELEASE_DEFAULTS": "0"}, tt_metal_home="/")
    assert off["GPT_OSS_RELEASE_DEFAULTS"] == "0"  # (an explicit setting is kept)


def test_discover_cluster_closes_the_discovered_chips(monkeypatch):
    # tt_umd.TopologyDiscovery.discover() returns (the cluster descriptor, {chip: an open chip handle})
    descriptor, devices = _Descriptor(grid_links(2, 2)), {0: object(), 1: object()}
    discovery = types.SimpleNamespace(discover=lambda: (descriptor, devices))
    monkeypatch.setitem(sys.modules, "tt_umd", types.SimpleNamespace(TopologyDiscovery=discovery))
    assert galaxy_dp.discover_cluster() is descriptor
    assert devices == {}  # (the handles are released before any replica opens its chips)
    assert galaxy_dp.chip_links() == grid_links(2, 2)
