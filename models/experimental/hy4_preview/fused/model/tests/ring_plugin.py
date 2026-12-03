# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A pytest plugin for the MOCK: the root chip's launch-ring entry of every program ANY test prepares, in the order
of the launches (pytest ... -p models.experimental.hy4_preview.fused.model.tests.ring_plugin). test_launch_ring.py
sizes the plain DecodeModel's step; this sizes whatever model the test builds (the serving engine's: serve/tests/
test_board_engine.py), with that file's own functions (program_entry, the JIT cache's sizes by kernel name).

Lines (HY4_RINGSEQ): one a launch: its index, the program (the descriptor object's id), the root's non-binary bytes
and binaries (its largest kernel group), the site's group, the group of the padded riding fetch, the largest group's
kernels. At the end: the distinct programs. goal50/p1b/ringseq.py replays a run's launches through the host's layout.
"""

import os
import time

from loguru import logger

import ttnn


def pytest_configure(config):
    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        return
    from models.experimental.hy4_preview.fused.model.tests import test_launch_ring as R

    cache = R.Cache()
    real = ttnn.experimental.prepare_generic_op
    state = {"n": 0, "seen": {}}

    def wrapped(io, desc):
        t0 = time.time_ns() - 2_000_000
        out = real(io, desc)
        try:
            mc = ttnn.MeshCoordinate(0, 0)
            prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
        except Exception:
            return out
        try:
            cache.attribute(list(prog.kernels), t0)
            per_core = {}
            for kernel in prog.kernels:
                name = os.path.basename(str(kernel.kernel_source)).rsplit(".", 1)[0] + ":" + R.processors(kernel)[0]
                size = cache.bytes(kernel)
                for core in ttnn.corerange_to_cores(kernel.core_ranges):
                    try:
                        args = len(kernel.runtime_args[core.x][core.y])
                    except Exception:
                        args = 0
                    per_core.setdefault((core.x, core.y), []).append((name, size, args))
            groups = {}
            for core, ks in per_core.items():
                groups.setdefault(tuple(n for n, _, _ in ks), []).append(core)
            up = lambda v: -(-v // 16) * 16
            rta = max(
                (
                    up(sum(4 * max(per_core[c][i][2] for c in cores) for i in range(len(names))))
                    for names, cores in groups.items()
                ),
                default=0,
            )
            texts = {names: sum(s for _, s, _ in per_core[cores[0]]) for names, cores in groups.items()}
            text = max(texts.values(), default=0)
            top = max(texts, key=texts.get) if texts else ()
            cbs = max([int(f.buffer_index) + 1 for cb in prog.cbs for f in cb.format_descriptors], default=0)
            nb = rta + 16 * len(prog.semaphores) + 16 * cbs
            site = max((v for k, v in texts.items() if any(n.startswith("ihc_site:") for n in k)), default=0)
            fetch = max((v for k, v in texts.items() if any(n.startswith("site_fetch_pad:") for n in k)), default=0)
            logger.info(
                f"HY4_RINGSEQ {state['n']} {id(desc)} nb {nb} text {text} site {site} fetchpad {fetch} top {','.join(top)}"
            )
            state["seen"][id(desc)] = (nb, text, site, fetch, top)
            state["n"] += 1
        except Exception as e:  # (a sizing fault must not fail the test it rides in)
            logger.info(f"HY4_RINGSEQ fault {type(e).__name__}: {e}")
        return out

    ttnn.experimental.prepare_generic_op = wrapped
