# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The cells of the fast server. A cell = one program or a short chain with fixed inputs, kept resident on the
device with its reference outputs for as long as the window is open.

A cell class has:

    name      the request's ``cell``
    profile   "chip" (one chip, ``ttnn.CreateDevice(device_id=0)`` with a 32 MB trace region: the ``device`` fixture)
              or "mesh" (the 32 chips as every Hy4 job opens them)
    kind      how a candidate's kernels reach the program:
                "path"  the programs are built by a Python file OF THE CANDIDATE with absolute kernel paths
                        (``ttnn.generic_op``): another root is another program; the same root with other content
                        needs the caches cleared
                "cwd"   a stock op whose factory names its kernels relative to the working directory: the request
                        runs with the candidate's root as cwd, and the program cache is cleared whenever the root
                        or the content is not the one the cached program was built from
    bundle    globs (relative to the candidate's root) of the files the programs are built from
    setup(session, opts)                     the resident inputs and references (once a window, extended on demand)
    run(session, candidate, mode, opts, scope, result)
                                             builds the candidate's programs, runs, compares, times; everything it
                                             allocates goes through ``scope``
    teardown()                               frees the resident tensors
"""

from __future__ import annotations


def registry() -> dict:
    from . import dec_router, dec_site, decode, ihc_site, pytest_fn, routed, sliced

    return {
        cls.name: cls
        for cls in (
            ihc_site.IhcSite,
            ihc_site.IhcSite32,
            routed.Routed,
            routed.Unit,
            sliced.Sliced,
            pytest_fn.PyTest,
            decode.Decode,
            dec_router.DecRouter,
            dec_site.DecSite,
        )
    }
