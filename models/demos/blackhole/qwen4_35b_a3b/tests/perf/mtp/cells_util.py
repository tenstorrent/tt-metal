"""Stdlib-only helpers of the ring harness (``run_mtp_ring.py`` / ``run_mtp_v2.py``): host-testable without ttnn (``tests/test_ring_cells_no_device.py``)."""

CELL_MODES = ("g1", "loop")  # ``--cells``: the modes that build, run and close their own model


def ref_rows(B: int, h: int, dup: bool = False) -> list[int]:
    """Row of the pair-dup reference (``wp4/ref_ring_L40_dup32.json``: rows u and 16 + u carry prompt u) that V2 user u must equal: user u sits on pair u // h
    (h = users per pair, ``bconfig.pair_users``) and has prompt u, or prompt 0 with ``dup`` (every user the same prompt: B = 2 dup prompt = the B = 1 cost proxy).
    """
    return [16 * (u // h) + (0 if dup else u) for u in range(B)]


def parse_cells(spec: str, default_live: int, default_pair_users: int = 0) -> list[tuple[str, int, int]]:
    """``"g1@2,g1@4,loop@1/1"`` -> ``[("g1", 2, 0), ("g1", 4, 0), ("loop", 1, 1)]``: mode ``@`` B, optionally ``/`` users per pair (B = 1 / odd B need it).
    A cell without ``@B`` runs at ``--live``.  One device open, one model per cell (built and closed in turn)."""
    out = []
    for item in spec.split(","):
        mode, _, rest = item.strip().partition("@")
        if mode not in CELL_MODES:
            raise ValueError(f"--cells: mode must be one of {CELL_MODES}, got {item!r}")
        b, _, pu = rest.partition("/")
        out.append((mode, int(b) if b else default_live, int(pu) if pu else default_pair_users))
    return out
