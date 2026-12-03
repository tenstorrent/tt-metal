# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Run pytest files on ONE device open (hosts where an open after a clean process exit fails DRAM training need an
audited reset before every open: .32 / .44). Opens a mesh once (OO_MESH, default 1x1; OO_TRACE_BYTES trace region,
default 8 MiB), then pytest.main on the files given as arguments, --noconftest, with a plugin whose fixtures stand in
for the repo's: ``mesh_device`` / ``device`` = this mesh (an indirect parametrization's value is ignored),
``device_params`` = {} and ``expect_error`` (re.search on the error text, as conftest.py's). The mesh closes once.
Prints ONE_OPEN_RESULT <pytest rc>; exits with it."""

from __future__ import annotations

import contextlib
import os
import re
import sys

import pytest

import ttnn


class _Plugin:
    def __init__(self, mesh):
        self._mesh = mesh

    @pytest.fixture
    def mesh_device(self, request):
        yield self._mesh
        ttnn.synchronize_device(self._mesh)

    @pytest.fixture
    def device(self, request):
        yield self._mesh
        ttnn.synchronize_device(self._mesh)

    @pytest.fixture
    def device_params(self, request):
        return getattr(request, "param", {})

    @pytest.fixture
    def expect_error(self):
        @contextlib.contextmanager
        def expect_error_(error, message):
            try:
                yield
            except error as e:
                assert re.search(message, str(e)), f"expected {error} matching {message!r}, got: {e}"
                return
            raise AssertionError(f"expected {error} matching {message!r}, nothing was raised")

        return expect_error_


def main(files):
    r, c = (int(v) for v in os.environ.get("OO_MESH", "1x1").split("x"))
    trace = int(os.environ.get("OO_TRACE_BYTES", str(8 << 20)))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(r, c), trace_region_size=trace)
    print(f"ONE_OPEN mesh {r}x{c} trace_region {trace} ttnn {ttnn.__file__}", flush=True)
    try:
        rc = int(
            pytest.main(
                ["--noconftest", "-p", "no:cacheprovider", "-o", "addopts=", "--import-mode=importlib", "-s", "-v"]
                + list(files),
                plugins=[_Plugin(mesh)],
            )
        )
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"ONE_OPEN_RESULT {rc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
