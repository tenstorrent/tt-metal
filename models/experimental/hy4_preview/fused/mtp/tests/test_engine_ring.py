# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The SERVING form on the longer kernel config ring, on the mock: the engine's own test
(fused/serve/tests/test_board_engine.py: the prefill stack, the pool, the decode model, with HY4_BE_DRAFT the draft
form) with the mesh opened as fused/model/decode_model.py ring_worker_l1 says. Every program is prepared: the mock
raises "Statically allocated circular buffers ... clash with L1 buffers" with the bytes that are missing when the
form's L1 does not leave the ring its extra bytes (HY4_RING_EXTRA=<bytes> for a shorter one).

    HY4_MOCK=1 HY4_PDM_SHARED=1,2 HY4_BE_DRAFT=2 HY4_BE_STAGES=blocks pytest <this file>
"""

import os

from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.tt import prefill_bridge as pb

_real = pb.device_params
_draft = os.environ.get("HY4_BE_DRAFT", "") != ""
pb.device_params = lambda *a, **k: dict(_real(*a, **k), worker_l1_size=DM.ring_worker_l1(draft=_draft))

from models.experimental.hy4_preview.fused.serve.tests.test_board_engine import *  # noqa: E402,F401,F403
