# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1D (relpf/P1D_PLAN.md section 2.1 / 2.2): the Python twin of moe_block_ttnn/common/mesh_routing_1d (Plan1D), for the
Python-built programs (window / snapshot / feed sends), and the kernel route snippet for their inline sources.

On a 1D fabric (FABRIC_1D lines, FABRIC_1D_RING rings) a packet travels one line (a mesh row or column) by hop count and
can not turn: every pair's route is one leg (same row / column) or two legs through a turn chip, where the sender's op
relays it. Coordinates are the mesh view's (r, c); X = along a row (c), Y = along a column (r). Directions are the
moe_block DIRS ("X+", "X-", "Y+", "Y-"). A ring takes the shorter way, a tie goes + (identical to the C++ Plan1D;
tests/test_route_1d_cpu.py checks the two against each other)."""

from __future__ import annotations

from dataclasses import dataclass

DIRS = ("X+", "X-", "Y+", "Y-")


def fabric_kind(cfg=None) -> str:
    """'2d' | 'line' | 'ring' of the open fabric (or of cfg)."""
    import ttnn

    cfg = ttnn.get_fabric_config() if cfg is None else cfg
    fc = ttnn.FabricConfig
    if cfg == fc.FABRIC_1D:
        return "line"
    if cfg == fc.FABRIC_1D_RING:
        return "ring"
    return "2d"


def is_1d(cfg=None) -> bool:
    return fabric_kind(cfg) != "2d"


def wraps(cfg=None) -> tuple[bool, bool]:
    """(wrap X, wrap Y) the routes use: the 2D torus axes, both on FABRIC_1D_RING, none on FABRIC_1D."""
    import ttnn

    cfg = ttnn.get_fabric_config() if cfg is None else cfg
    fc = ttnn.FabricConfig
    tx = {getattr(fc, n) for n in ("FABRIC_2D_TORUS_XY", "FABRIC_2D_TORUS_X", "FABRIC_1D_RING") if hasattr(fc, n)}
    ty = {getattr(fc, n) for n in ("FABRIC_2D_TORUS_XY", "FABRIC_2D_TORUS_Y", "FABRIC_1D_RING") if hasattr(fc, n)}
    return cfg in tx, cfg in ty


@dataclass(frozen=True)
class Route:
    n: int  # 0 self, 1 one leg, 2 two legs via `turn`
    legs: tuple  # ((dir, hops), ...)
    turn: tuple  # (r, c)


def _step(n: int, a: int, b: int, wrap: bool) -> tuple[int, int]:
    if a == b:
        return 0, 0
    if wrap and n > 2:
        f = (b - a) % n
        plus = 2 * f <= n
        return (1 if plus else -1), (f if plus else n - f)
    return (1 if b > a else -1), abs(b - a)


def route(src, dst, R: int, C: int, wrap_x: bool, wrap_y: bool, x_first: bool = True) -> Route:
    """The Plan1D route from src (r, c) to dst (r, c) on an R x C mesh (wrap_*: the axis is a ring and > 2 chips)."""
    (sr, sc), (tr, tc) = src, dst
    if (sr, sc) == (tr, tc):
        return Route(0, (), (tr, tc))
    sx, hx = _step(C, sc, tc, wrap_x)
    sy, hy = _step(R, sr, tr, wrap_y)
    lx = ("X+" if sx > 0 else "X-", hx)
    ly = ("Y+" if sy > 0 else "Y-", hy)
    if hy == 0:
        return Route(1, (lx,), (tr, tc))
    if hx == 0:
        return Route(1, (ly,), (tr, tc))
    if x_first:
        return Route(2, (lx, ly), (sr, tc))
    return Route(2, (ly, lx), (tr, sc))


def pack(r: Route, C: int) -> int:
    """Plan1D packed word: dir0 | hops0 << 2 | dir1 << 8 | hops1 << 10 | turn index << 16 | n << 24."""
    legs = list(r.legs) + [("X+", 0)] * (2 - len(r.legs))
    w = DIRS.index(legs[0][0]) | legs[0][1] << 2 | DIRS.index(legs[1][0]) << 8 | legs[1][1] << 10
    return w | (r.turn[0] * C + r.turn[1]) << 16 | r.n << 24


# The kernel side (moe_block_ttnn/common/kernels/route_1d.hpp) as text, for the Python-built inline kernels: put it after
# the fabric includes; call p1d_route(hdr, chip, mesh, hops) with the host's leg hops (1 for a neighbour send).
ROUTE_1D_SNIPPET = r"""
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
#define P1D_FABRIC_IS_1D 0
#else
#define P1D_FABRIC_IS_1D 1
#endif
template <typename Header>
inline void p1d_route(volatile tt_l1_ptr Header* h, uint16_t dst_chip, uint16_t dst_mesh, uint8_t hops) {
#if P1D_FABRIC_IS_1D
    (void)dst_chip; (void)dst_mesh;
    (void)tt::tt_fabric::fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(h), static_cast<uint16_t>(hops));
#else
    (void)hops;
    (void)tt::tt_fabric::fabric_set_unicast_route(h, dst_chip, dst_mesh);
#endif
}
"""
