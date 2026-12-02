# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""FFN_FEED (P.36): the attn_residual pass writes the MoE head's input on every chip of the TP group.

Under OWN_ROWS each chip holds S/(SP TP) whole rows; the MoE block's fused head takes the column split [S/SP, H/TP].
With NORM_IN_MHC the attn_residual's mhc_post (collapse_pre + norm_weight) already writes ffn_norm's output; with
FFN_FEED its feed_output option also sends each 1280-column block of it into the TP peer's head input (a persistent
buffer at the same address on every chip, tt/moe_block_main_adapter.py feed_buffer) over the fabric, so the MoE layer
runs no all_to_all_async_generic. This module makes the op's two global semaphores (ready, arrival) once a mesh, at
load, before the MoE blocks place their persistent L1 (they would move under a later allocation)."""

from __future__ import annotations

import ttnn

from .cores import worker_cores
from .settings import settings

_SEMS: dict = {}  # id(mesh) -> (mesh, [handles], [addresses])


def links() -> int:
    return int(settings.get("FFN_FEED_LINKS"))


def prepare(mesh) -> list[int] | None:
    """The feed's [ready, arrival] global-semaphore addresses for ``mesh`` (made on the first call: over the capped
    worker grid, at 0, a device sync so every chip's zero has landed before any chip's first call). None when
    FFN_FEED is off."""
    if settings.get("FFN_FEED") != "on":
        return None
    hit = _SEMS.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        check_1d(mesh)
        crs = worker_cores(mesh)
        handles = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]
        ttnn.synchronize_device(mesh)  # (load time, once a mesh)
        hit = _SEMS[id(mesh)] = (mesh, handles, [int(ttnn.get_global_semaphore_address(h)) for h in handles])
    return hit[2]


def check_1d(mesh, axis: int = 1) -> None:
    """FABRIC_1D / FABRIC_1D_RING (p1d): the feed kernel (mhc_post_feed_sender.cpp feed_route) sends to group position
    t on the connection of side(me, t) (the fabric's first-hop direction, mhc_post_stats_program_factory.cpp
    feed_table) with the hops counted that way along the group's line: "-" is the side of me - 1 (me > 0), "+" the side
    of me + 1 (me = 0). Checked here for every pair against the fabric's own directions (ttnn.
    get_eth_forwarding_direction): the walk lands on t, without crossing a wrap the fabric does not have. 2D: nothing to
    check."""
    from . import route_1d

    if not route_1d.is_1d():
        return
    R, C = tuple(mesh.shape)
    G = C if axis == 1 else R
    ring = route_1d.wraps()[0 if axis == 1 else 1] and G > 2
    node = lambda ch: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))  # noqa: E731
    for r in range(R):
        for c in range(C):
            me = c if axis == 1 else r
            at = (lambda t: (r, t)) if axis == 1 else (lambda t: (t, c))  # noqa: E731
            fwd = lambda t: ttnn.get_eth_forwarding_direction(mesh, node(at(me)), node(at(t)))  # noqa: E731
            for t in range(G):
                if t == me:
                    continue
                d = fwd(t)
                plus = d != fwd(me - 1) if me > 0 else d == fwd(1)
                hops = (t - me) % G if plus else (me - t) % G
                end = me + hops if plus else me - hops
                assert d is not None and (ring or 0 <= end < G) and end % G == t, (
                    f"FFN_FEED on a 1D fabric: chip {(r, c)} -> group position {t}: direction {d}, the feed kernel "
                    f"would send {hops} hops {'+' if plus else '-'} (lands at {end}); set DS41_FFN_FEED=off"
                )
