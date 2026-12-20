# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FZ_SDPA_KC=1 (default OFF, read at call time): the decode sparse SDPA (tt/sdpa2.sparse_sdpa_v2) reuses the tilized top-k keys
of the layer that selected them.

Why: a compressed layer's index row is [ring rows of the window | top-k page rows]. Every layer after an index-source layer (3-7 after 2,
9-13 after 8, ..., 37-39 after 36) takes the SAME top-k ids (st["topk_ids"]) translated through the same page table, and its kv source's
page rows are only written by the owner layer, which runs first. So key chunks 1..4 of a row (index entries 128..639: top-k entries only,
the ring has <= 128 entries) gather the same pool rows and tilize them into the same bfp8_b tiles in every layer of the group. The SDPA
of 30 of 40 layers spends ~10 us gathering 128 random 512 B rows per core and tilizing them.

Roles (per layer, ``role``): the index-source layer ("w") writes, after its tilize, the 64 K tiles of each chunk c >= 1 plus the chunk's
128 index entries to page t * 4 + c - 1 of one DRAM buffer per mesh device; the following layers ("r") read that page (issued at program
start, before the index row exists) and use the tiles only if the stored 128 entries equal their own (else the stock gather + tilize).
Equal entries name the same pool rows, which no program between the two layers writes, so the tiles are the bytes the stock tilize would
produce: the lever is bit-exact. Window layers (ratio 0) and chunk 0 (the ring rows, written every layer) keep the stock path.

DSV41_FZ_SDPA_KCH=1 (default OFF): in the cache readers (and the window layers) the 128 rows of chunk 0 (the ring) are gathered one
32-row slab per core by the row's cores 1..4, which the cache leaves idle, and written into core 0's K_RM (sdpa2 S2_KCH).

The buffer is allocated once per mesh device when the layer is built (``alloc``: DSV41_FZ_SDPA_KC or DSV41_FZ_SDPA_KC_ALLOC set at build).
"""

import os

TILE_BYTES = 64 * 1088  # 4 key-row tiles x 16 head-dim tiles, bfp8_b
PAGE = TILE_BYTES + 128 * 4  # + the chunk's 128 index entries
MAX_ROWS = 32
MAX_PAGES = MAX_ROWS * 4

_BUF = {}
_LOGGED = set()


def enabled():
    return os.environ.get("DSV41_FZ_SDPA_KC", "0") == "1"


def _log_once(msg):
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        print(f"DSV41_FZ_SDPA_KC: {msg}", flush=True)


def alloc(md):
    """the cache buffer of mesh device md, zero-filled (zero index entries never equal a chunk that exists: a chunk c >= 1 exists only
    with valid entries, which are distinct rows), allocated at layer build when the flag is set then"""
    if not (enabled() or os.environ.get("DSV41_FZ_SDPA_KC_ALLOC", "0") == "1"):
        return None
    key = id(md)
    if key not in _BUF:
        import torch

        import ttnn

        _BUF[key] = ttnn.from_torch(
            torch.zeros(1, 1, MAX_PAGES, PAGE, dtype=torch.uint8),
            device=md,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        _log_once(f"cache buffer {MAX_PAGES} pages x {PAGE} B per device")
    return _BUF[key]


def role(layer):
    """'w' (index-source layer: it selects the ids), 'r' (compressed layer that takes them from the previous index-source layer) or
    None (window layer)"""
    if not getattr(layer, "ratio", 0):
        return None
    return "w" if getattr(layer, "indexer", None) is not None else "r"


def helpers_enabled():
    return os.environ.get("DSV41_FZ_SDPA_KCH", "0") == "1"


def kc_arg(layer):
    """the sparse_sdpa_v2 ``kc`` argument of this layer's call, or None.
    DSV41_FZ_SDPA_KC: role w / r with the cache buffer. DSV41_FZ_SDPA_KCH (chunk-0 helpers): on the cache readers (their cores 1..4
    mostly take their chunk from the cache and are free) and on the window layers (one chunk per row: cores 1..4 idle), role n
    there (no cache)."""
    kc, kch = enabled(), helpers_enabled()
    if not (kc or kch):
        return None
    r = role(layer)
    if kc and r is not None:
        buf = _BUF.get(id(layer.mesh_device))
        if buf is None:
            _log_once(
                "flag on but no cache buffer (allocated at build only when DSV41_FZ_SDPA_KC or DSV41_FZ_SDPA_KC_ALLOC is set)"
            )
        else:
            return dict(role=r, buf=buf, helpers=kch and r == "r")
    if kch and r is None:
        return dict(role="n", buf=None, helpers=True)
    return None
