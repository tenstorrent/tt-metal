# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt-metal API differences the model meets across the trees it runs on (rel6 base 61accc64b6c vs the rebase on 4cb3864147e).

``setup_routing_plane_connection``: the newer ttnn takes the MeshDevice as its FIRST argument (the fabric connection helpers
resolve topology / links through a MeshDevice, upstream #61503 / #61509); the older one does not. ``routing_plane_connection``
calls whichever form the loaded ttnn has (decided once from the nanobind signature)."""

import ttnn

_NEEDS_MD = None


def _needs_md():
    global _NEEDS_MD
    if _NEEDS_MD is None:
        doc = (getattr(ttnn.setup_routing_plane_connection, "__doc__", None) or "").lstrip()
        _NEEDS_MD = doc.startswith("setup_routing_plane_connection(mesh_device")
    return _NEEDS_MD


def routing_plane_connection(md, src, dsts, links, prog, kernel_idx, core):
    """ttnn.setup_routing_plane_connection on either API: -> the fabric runtime args to append to the kernel's runtime args."""
    if _needs_md():
        return ttnn.setup_routing_plane_connection(md, src, dsts, links, prog, kernel_idx, core)
    return ttnn.setup_routing_plane_connection(src, dsts, links, prog, kernel_idx, core)
