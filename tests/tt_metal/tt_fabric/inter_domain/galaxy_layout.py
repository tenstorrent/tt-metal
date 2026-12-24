#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Device lists for two inter-domain domains on one Blackhole Galaxy, checked against its links.

Usage: galaxy_layout.py <cluster_desc.yaml> <layout> [long|short]
Prints "<revision> <devices A> <devices B>" (lists in run_inter_domain_sanity.sh form) for a layout of
mesh_graph_descriptors/<layout>_domain.textproto, each domain a long-edge tray pair (the default) or a short-edge one,
which holds the 4-link A8-A8 pair. Exits 1, listing what is missing,
if a mesh isn't linked as its shape needs, two meshes the descriptor connects have fewer than 4 links between them, or
the domains don't link. Notes on stderr, without failing, a pair inside a domain with more than 2 links: the fabric
routes on 2 planes, so the extra links go unused.

Device ids are UMD logical ids, the same on both revisions: tray T1 = 0-7, T2 = 8-15, T4 = 16-23, T3 = 24-31, A1-A8 in
id order. The revision (board_id bits [35:32], 3 or more is Rev C) changes which trays abut on the long edge: Rev A/B
T1+T3 and T2+T4, Rev C T1+T2 and T3+T4; the short edge pairs the others. A domain is its first tray in id order, then
its partner reversed.
"""
import collections
import sys

import yaml

# layout -> (pairing -> (domain A, domain B)), and the mesh pairs its descriptor connects
LAYOUTS = {
    "dual_2x4": (
        {
            "t13": ("0,1,2,3,4,5,6,7:31,30,29,28,27,26,25,24", "8,9,10,11,12,13,14,15:23,22,21,20,19,18,17,16"),
            "t12": ("0,1,2,3,4,5,6,7:15,14,13,12,11,10,9,8", "24,25,26,27,28,29,30,31:23,22,21,20,19,18,17,16"),
        },
        [(0, 1)],
    ),
    "quad_1x4": (
        {
            "t13": ("0,1,2,3:4,5,6,7:31,30,29,28:27,26,25,24", "8,9,10,11:12,13,14,15:23,22,21,20:19,18,17,16"),
            "t12": ("0,1,2,3:4,5,6,7:15,14,13,12:11,10,9,8", "24,25,26,27:28,29,30,31:23,22,21,20:19,18,17,16"),
        },
        [(0, 1), (1, 2), (2, 3)],
    ),
    "mixed_2x4_1x4_1x4": (
        {
            "t13": ("0,1,2,3,4,5,6,7:31,30,29,28:27,26,25,24", "8,9,10,11,12,13,14,15:23,22,21,20:19,18,17,16"),
            "t12": ("0,1,2,3,4,5,6,7:15,14,13,12:11,10,9,8", "24,25,26,27,28,29,30,31:23,22,21,20:19,18,17,16"),
        },
        [(0, 1), (0, 2)],
    ),
}
# (revision, edge) -> the tray pairing
PAIRING = {("AB", "long"): "t13", ("AB", "short"): "t12", ("C", "long"): "t12", ("C", "short"): "t13"}


def main():
    edge = sys.argv[3] if len(sys.argv) == 4 else "long"
    if len(sys.argv) not in (3, 4) or sys.argv[2] not in LAYOUTS or edge not in ("long", "short"):
        sys.exit(f"usage: {sys.argv[0]} <cluster_desc.yaml> <{'|'.join(LAYOUTS)}> [long|short]")
    with open(sys.argv[1]) as f:
        cd = yaml.safe_load(f)
    board_id = {k: v for e in cd["boards"][0] for k, v in e.items()}["board_id"]
    rev = "C" if ((board_id >> 32) & 0xF) >= 3 else "AB"
    by_pairing, connected = LAYOUTS[sys.argv[2]]
    lists = by_pairing[PAIRING[rev, edge]]

    links = collections.Counter(tuple(sorted((a["chip"], b["chip"]))) for a, b in cd["ethernet_connections"])

    def n(a, b):
        return links.get(tuple(sorted((a, b))), 0)

    def between(xs, ys):
        return sum(n(a, b) for a in xs for b in ys)

    problems = []

    def chain(where, chips):
        for a, b in zip(chips, chips[1:]):
            if n(a, b) < 2:
                problems.append(f"{where}: {a}-{b} has {n(a, b)} links")

    domains = {}
    for name, spec in zip("AB", lists):
        meshes = [[int(d) for d in m.split(",")] for m in spec.split(":")]
        domains[name] = meshes
        for i, mesh in enumerate(meshes):
            if len(mesh) == 8:  # a 2x4, row-major
                for row in (mesh[:4], mesh[4:]):
                    chain(f"domain {name} mesh {i} row", row)
                for a, b in zip(mesh[:4], mesh[4:]):
                    chain(f"domain {name} mesh {i} column", [a, b])
            else:
                chain(f"domain {name} mesh {i}", mesh)
        for i, j in connected:
            if between(meshes[i], meshes[j]) < 4:
                problems.append(f"domain {name} mesh {i} to mesh {j}: {between(meshes[i], meshes[j])} links, need 4")
        chips = sum(meshes, [])
        for a in chips:
            for b in chips:
                if a < b and n(a, b) > 2:
                    print(
                        f"NOTE: domain {name}: {a}-{b} has {n(a, b)} links inside the domain; 2 are used",
                        file=sys.stderr,
                    )
    cross = between(sum(domains["A"], []), sum(domains["B"], []))
    if cross == 0:
        problems.append("no links between domain A and domain B")
    for p in problems:
        print("MISSING:", p, file=sys.stderr)
    if problems:
        sys.exit(1)
    print(rev, *lists)


if __name__ == "__main__":
    main()
