# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Link check for the GLM-5.3 multi-host decode: the two ranks of a ``tt-run`` job (``run_multihost_decode.sh
--link-check``) open their meshes on the two-mesh fabric and pass per-chip rows over the same rank-scoped sockets the
decode's boundary links use (:func:`~models.experimental.glm53.tt.decode.model.rank_socket`):

``GLM53_LINK_LAYOUT=wrap`` (the default, the decode's 8-stage MTP layout: stage ranks ``0,1,1,1,1,0,0,0``):

* forward: rank 0's first ``tp x 1`` column (stage 0) -> rank 1's first column (stage 1);
* back: rank 1's last column (stage 4) -> rank 0's second column (stage 5).

``GLM53_LINK_LAYOUT=chain`` (rank 0 the first stages, rank 1 the rest):

* forward: rank 0's last column -> rank 1's first column (a hidden row crossing to the next host);
* back: rank 1's first column -> rank 0's first column (the token loop's packet to stage 0).

Rank 1 echoes what it received (from its back column: a copy through the host when that is not the forward one); both sides compare byte for byte with the seeded rows, then time round trips.
Prints ``LINK OK`` on each rank or exits non-zero.
"""

from __future__ import annotations

import os
import sys
import time

import torch

import ttnn
from models.experimental.glm53.tests.conftest import FABRIC
from models.experimental.glm53.tt.decode.model import rank_socket

D = 6144  # one hidden row, as the decode stages pass
ROUNDS = int(os.environ.get("GLM53_LINK_ROUNDS", 100))


def main() -> int:
    shape = tuple(int(v) for v in os.environ.get("GLM53_MESH_SHAPE", "8x4").lower().split("x"))
    ttnn.set_fabric_config(FABRIC)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    rank, world = int(ttnn.distributed_context_get_rank()), int(ttnn.distributed_context_get_size())
    tag = f"[link rank {rank}]"
    if world != 2:
        print(f"{tag} needs a 2-rank job, got {world}", flush=True)
        return 2
    cols = [mesh.create_submesh(ttnn.MeshShape(shape[0], 1), ttnn.MeshCoordinate(0, c)) for c in range(shape[1])]
    layout = os.environ.get("GLM53_LINK_LAYOUT", "wrap")
    assert layout in ("wrap", "chain"), layout
    # (rank 0's forward sender, rank 1's forward receiver, rank 1's back sender, rank 0's back receiver)
    if layout == "wrap":
        tx0, rx1, tx1, rx0 = cols[0], cols[0], cols[-1], cols[min(1, len(cols) - 1)]
    else:
        tx0, rx1, tx1, rx0 = cols[-1], cols[0], cols[0], cols[0]
    print(f"{tag} mesh {tuple(mesh.shape)} open, {len(cols)} columns", flush=True)

    # first hop and link count from each local chip toward the peer mesh's chips (as deepseek_v41_flash's xhost check)
    peer = 1 - rank
    names = {0: "E", 1: "W", 2: "N", 3: "S", 4: "Z"}
    routed = 0
    for r in range(shape[0]):
        line = []
        for c in range(shape[1]):
            src = mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            hops = []
            for pc in range(shape[1]):
                dst = ttnn.FabricNodeId(ttnn.MeshId(peer), r * shape[1] + pc)
                d = ttnn.get_eth_forwarding_direction(mesh, src, dst)
                n = len(list(ttnn.get_forwarding_link_indices(mesh, src, dst)))
                routed += n > 0
                hops.append(f"{names.get(d, d) if d is not None else '-'}{n}")
            line.append(f"({r},{c})D{src.chip_id}->[{' '.join(hops)}]")
        print(f"{tag} routes to mesh {peer} row {r} cols 0..: {'  '.join(line)}", flush=True)
    if not routed:
        # a RELAXED inter-mesh connection comes up with zero links when no cable between the Galaxies trains; only a
        # route lookup shows it (the sends would fail on "0 available fabric links")
        print(
            f"{tag} LINK FAILED: no fabric route from any chip to mesh {peer}; the Galaxies are not cabled to each "
            "other (or the cables did not train): see the 'Inter-mesh routing (relaxed)' warnings",
            flush=True,
        )
        ttnn.close_mesh_device(mesh)
        return 1
    if os.environ.get("GLM53_LINK_ROUTES_ONLY"):
        ttnn.close_mesh_device(mesh)
        return 0

    rows = torch.randn(shape[0], 1, 1, D, generator=torch.Generator().manual_seed(1234)).to(torch.bfloat16)

    def on(dev, t=None):
        return ttnn.from_torch(
            torch.zeros_like(rows) if t is None else t,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )

    def host(t, dev):
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))

    # both ranks build the sockets in the same order: forward, then back
    ttnn.distributed_context_barrier()
    t0 = time.perf_counter()
    if rank == 0:
        fwd = rank_socket(tx0, 0, 1)
        back = rank_socket(rx0, 1, 0)
    else:
        fwd = rank_socket(rx1, 0, 1)
        back = rank_socket(tx1, 1, 0)
    print(f"{tag} sockets connected in {time.perf_counter() - t0:.2f} s", flush=True)

    ok = True
    if rank == 0:
        src, dst = on(tx0, rows), on(rx0)
        ttnn.experimental.send_direct_async(src, fwd)
        ttnn.experimental.recv_direct_async(dst, back)
        got = host(dst, rx0)
        ok = torch.equal(got, rows)
        print(f"{tag} echo {'matches' if ok else 'DIFFERS from'} the rows sent", flush=True)
        t0 = time.perf_counter()
        for _ in range(ROUNDS):
            ttnn.experimental.send_direct_async(src, fwd)
            ttnn.experimental.recv_direct_async(dst, back)
        ttnn.synchronize_device(rx0)
        dt = (time.perf_counter() - t0) / ROUNDS
        print(f"{tag} {ROUNDS} round trips, {dt * 1e6:.0f} us each (host-dispatched, both hops)", flush=True)
    else:
        buf = on(rx1)
        ttnn.experimental.recv_direct_async(buf, fwd)
        got = host(buf, rx1)
        ok = torch.equal(got, rows)
        print(f"{tag} forward rows {'match' if ok else 'DIFFER'}", flush=True)
        echo = buf if tx1 is rx1 else on(tx1, got)  # the back link's sender holds what came in
        ttnn.experimental.send_direct_async(echo, back)
        for _ in range(ROUNDS):
            ttnn.experimental.recv_direct_async(buf, fwd)
            ttnn.experimental.send_direct_async(echo, back)
        ttnn.synchronize_device(rx1)
        ttnn.synchronize_device(tx1)

    ok_all = ok
    ttnn.distributed_context_barrier()
    for c in cols:
        ttnn.synchronize_device(c)
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    print(f"{tag} {'LINK OK' if ok_all else 'LINK FAILED'}", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
