# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a pass of DecodeModel goes between the host and the device: the host calls of one ``step`` timed one by one
(the id write, the positions, the RoPE tables, the contexts, the trace replay with its synchronize, the id read),
next to the replay alone (20 replays behind one synchronize).

    HY4_MOCK=1 pytest <this file>
    HY4_DM_LAYERS=78 HY4_DM_SPLIT=tp8g4 pytest <this file> -x

8 rows of different texts (two rows from each of four goldens, the second one 7 tokens behind the first), so the
expert union is that of unrelated rows. Lines start with HY4_HS.
"""

import os
import time

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

STEPS = 48
ORDER = os.environ.get("HY4_DM_ORDER", "present")  # "shared": every MoE layer's gate | up in the shared order


class Clock:
    def __init__(self):
        self.s, self.n = {}, {}

    def wrap(self, owner, name, key=None):
        key, inner = key or name, getattr(owner, name)

        def timed(*a, **k):
            t0 = time.perf_counter()
            try:
                return inner(*a, **k)
            finally:
                self.s[key] = self.s.get(key, 0.0) + time.perf_counter() - t0
                self.n[key] = self.n.get(key, 0) + 1

        return inner, timed

    def reset(self):
        self.s, self.n = {}, {}


@pytest.mark.timeout(0)
def test_host_share(monkeypatch):
    texts = [TD.golden_of(p) for p in (31, 1000, 1022, 3000)]
    feeds = []
    for r in range(ROWS):
        ids = [int(t) for t in texts[r % 4]["input_ids"]]
        feeds.append(ids[7 * (r // 4) :])
    label = f"host share of a pass [{TD.LAYERS} layers, experts {TD.SPLIT}, order {ORDER}]"
    model = DecodeModel.open(
        layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT, expert_order=ORDER
    )
    try:
        model.step([0] * ROWS, [0] * ROWS)
        model.step([0] * ROWS, [1] * ROWS)
        for r in range(ROWS):
            model.reset_row(r)
        clock = Clock()
        for owner, name, key in (
            (model.ein, "write_ids", "ids write"),
            (model.st, "set_positions", "positions"),
            (model.st, "set_rope", "rope write"),
            (model.st, "set_contexts", "contexts"),
            (ttnn, "execute_trace", "replay call"),
            (ttnn, "synchronize_device", "synchronize"),
            (EF, "read_ids", "ids read"),
        ):
            inner, timed = clock.wrap(owner, name, key)
            monkeypatch.setattr(owner, name, timed)
        whole = []
        for s in range(STEPS):
            if s == 8:
                clock.reset()
                whole = []
            t0 = time.perf_counter()
            model.step([feeds[r][s] for r in range(ROWS)], [s] * ROWS)
            whole.append(time.perf_counter() - t0)
        if is_mock():
            logger.info(f"HY4_HS {label}: compiled and stepped on the mock; calls timed {sorted(clock.n)}")
            return
        n = len(whole)
        parts = {k: 1e3 * v / n for k, v in clock.s.items()}
        step_ms = 1e3 * sum(whole) / n
        monkeypatch.undo()
        # the replay alone: the last step's inputs again, 20 replays behind one synchronize, three times
        alone = []
        for _ in range(3):
            ttnn.synchronize_device(model.mesh)
            t0 = time.perf_counter()
            for _ in range(20):
                ttnn.execute_trace(model.mesh, model.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(model.mesh)
            alone.append(1e3 * (time.perf_counter() - t0) / 20)
        status = model.status()
        logger.info(
            f"HY4_HS {label}: a step() of 8 rows of different texts {step_ms:.2f} ms on the host (mean of {n}, min "
            f"{1e3 * min(whole):.2f}, max {1e3 * max(whole):.2f}); its calls, ms a step: "
            f"{ {k: round(v, 3) for k, v in sorted(parts.items(), key=lambda kv: -kv[1])} }; not in these calls "
            f"{step_ms - sum(parts.values()):.3f} ms; the replay alone (20 behind one synchronize) "
            f"{[round(v, 3) for v in alone]} ms; status {status or 'at rest'}"
        )
        assert not status, status
    finally:
        model.close()
