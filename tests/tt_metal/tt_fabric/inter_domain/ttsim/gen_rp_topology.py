#!/usr/bin/env python3
"""Peer table for a 32-chip BH sim that exercises inter-domain routing-plane mismatch (#65595).

Grid: chip = 4*row + col, rows 0..7, cols 0..3 (tray t = rows 2t, 2t+1, so meshes match the tray/half groupings
the topology mapper places). Domain A = rows 0-5 (chips 0-23): a 4x4 mesh (rows 0-3) and a 2x4 mesh (rows 4-5), so
it has VC1. Domain B = rows 6-7 (chips 24-31): one 2x4 mesh.
Intra-domain: 2 links per grid neighbour, no wrap (rows 3/4 are A's two meshes, linked as usual).
Inter-domain:
  - cardinal: row 5 <-> row 6, per column. Cols 1, 2: 2 links (no aux). Cols 0, 3: 4 links (2 owners + 2 aux
    with 2 planes): a cardinal aux on each side.
  - Z: chips 5 and 6, interior to A's 4x4 mesh, have all four cardinal sides inside it, so their cables to B are
    Z ports on A: 5 <-> 28 and 6 <-> 31, 4 links each, so 2 owners + 2 aux on Z (VC1). On B they land on a free
    cardinal side (S of row 7): another cardinal aux there.
Channels: N 0,1  S 2,3  W 4,5  E 6,7  extra cross-domain 8..11 (12, 13 are harvested on the served descriptor).
Usage: gen_rp_topology.py <pristine topology.h> <output topology.h>
"""
import sys

links = []  # (a, ca, b, cb), one direction; mirrored on output
used = {c: set() for c in range(32)}


def link(a, ca, b, cb):
    assert ca not in used[a] and cb not in used[b], (a, ca, b, cb)
    used[a].add(ca)
    used[b].add(cb)
    links.append((a, ca, b, cb))


def cid(r, c):
    return 4 * r + c


N, S, W, E = (0, 1), (2, 3), (4, 5), (6, 7)
for r in range(8):
    for c in range(4):
        if c + 1 < 4:
            for k in range(2):
                link(cid(r, c), E[k], cid(r, c + 1), W[k])
        if r + 1 < 8 and r != 5:  # rows 5/6 are the domain boundary, wired below
            for k in range(2):
                link(cid(r, c), S[k], cid(r + 1, c), N[k])
# cardinal inter-domain: row 5 S <-> row 6 N
for c in range(4):
    for k in range(2):
        link(cid(5, c), S[k], cid(6, c), N[k])
    if c in (0, 3):
        for k in range(2):
            link(cid(5, c), 8 + k, cid(6, c), 8 + k)
# Z inter-domain (on A): the interior chips of A's 4x4 mesh, into B's row 7 (free S side)
for a, b in ((5, 28), (6, 31)):
    for k in range(4):
        link(a, 8 + k, b, (S[0], S[1], 8, 9)[k])

rows = []
for a, ca, b, cb in links:
    rows.append((a, ca, b, cb))
    rows.append((b, cb, a, ca))
rows.sort()
body = "\n".join(
    "    " + " ".join("{%d, %d, %d, %d}," % r for r in rows[i:i + 8]) for i in range(0, len(rows), 8))
if len(sys.argv) > 2:
    s = open(sys.argv[1]).read()
    start = s.index("static constexpr EthLink ETH_PEER_TABLE_BH_GALAXY[] = {")
    end = s.index("};", start)
    s = (s[:start] + "static constexpr EthLink ETH_PEER_TABLE_BH_GALAXY[] = { // rp-mismatch sim: see gen_rp_topology.py\n"
         + body + "\n" + s[end:])
    open(sys.argv[2], "w").write(s)
print(f"{len(rows)} rows; max chans/chip {max(len(v) for v in used.values())}", file=sys.stderr)
