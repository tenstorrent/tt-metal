# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The fused collectives' pricing and persistent buffers in the C++ op, for tests and experiments: rs_prices /
choose_rs (and the AG pair), and _BUFS, the persistent gather / partial buffers per (mesh, name, shape) (deleting an
entry drops the buffer: the next call allocates a new one)."""
import collections.abc

from . import _op


def _mesh_check(mesh):
    """The fused collectives run on one axis of a 2D mesh (QB2's (1, 4) ring; a Galaxy's 8 x 4 mesh on either axis,
    GCL): the C++ op checks the axis and the groups."""
    if len(tuple(mesh.shape)) != 2:
        raise ValueError(f"the fused collectives need a 2D mesh, got {tuple(mesh.shape)}")


def topology(mesh, axis):
    """GCL: "ring" or "line": how the collectives run the groups of this mesh axis (the debug hook CCL_LINE=1 forces
    the line)."""
    return "ring" if _op().automatmul_ccl_topology(mesh, axis)[1] else "line"


def _prices(cw, S, activation=None):
    return dict(_op().automatmul_ccl_prices(cw, S, activation=activation))


def rs_prices(cw, S):
    """{"fused", "split", "decoupled", ...: us} of matmul_reduce_scatter at S rows (inf: the path cannot run)."""
    return _prices(cw, S)


def ag_prices(cw, S, activation=None):
    return _prices(cw, S, activation)


def choose_rs(cw, S):
    """The path matmul_reduce_scatter takes at S rows (unforced)."""
    return _op().automatmul_ccl_choose(cw, S)


def choose_ag(cw, S, activation=None):
    return _op().automatmul_ccl_choose(cw, S, activation=activation)


class _Bufs(collections.abc.MutableMapping):
    """(mesh id, name, shape) -> the persistent buffer (a mesh tensor) of the C++ op's collectives."""

    def _all(self):
        return {(m, n, tuple(s)): t for m, n, s, t in _op().automatmul_ccl_bufs()}

    def __getitem__(self, k):
        return self._all()[k]

    def __setitem__(self, k, v):
        raise TypeError("the collectives' buffers are allocated by the op")

    def __delitem__(self, k):
        if not _op().automatmul_ccl_drop_buf(k[0], k[1], list(k[2])):
            raise KeyError(k)

    def __iter__(self):
        return iter(list(self._all()))

    def __len__(self):
        return len(self._all())


_BUFS = _Bufs()
