# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The index-key scan of a full-indexer layer by the contexts actually present (goal50/shape): the piece's traced
latency on one chip (test_indexer_scan.py test_agentx_latency's measure: 20 replays behind one synchronize, 1 and 8
calls a trace) with
  every user at ONE context     16,384 / 93,654 / 215,110 / 535,958 positions, 8 users and 1 user (the others at
                                context 0, as an idle row is)
  the AgentX mix by rows in use the n shortest and the n longest of the eight AgentX contexts, n = 1, 2, 4, 8
and the stream alone for each. One chip, random keys in a store of 1M positions a user. Lines: HY4_SCAN contexts.
"""

import json
import os
import sys

from loguru import logger

from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc
from models.experimental.hy4_preview.fused.indexer_scan.tests import test_indexer_scan as T

CONTEXTS = [int(v) for v in os.environ.get("HY4_SCAN_CONTEXTS", "16384,93654,215110,535958").split(",")]


@T.one_chip
@T.board_only
def test_scan_contexts(mesh_device, monkeypatch):
    chip = int(os.environ.get("HY4_SCAN_CHIP", "0"))
    monkeypatch.setattr(T, "CHIP", chip)
    keys, q, w = T.random_case(8, T.AGENTX_ROWS, seed=13)
    keys_tensor = isc.keys_to_device(mesh_device, keys)
    qt, s = isc.device_query(q, w)
    mix = T.AGENTX_CONTEXTS
    cases = {}
    for c in CONTEXTS:
        cases[f"8 users at {c}"] = [c] * 8
        cases[f"1 user at {c}"] = [0] * 7 + [c]
    for n in (1, 2, 4, 8):
        cases[f"AgentX mix, the {n} shortest"] = mix[:n] + [0] * (8 - n)
        cases[f"AgentX mix, the {n} longest"] = [0] * (8 - n) + mix[8 - n :]
    cases["no row in use"] = [0] * 8
    for name, contexts in cases.items():
        rows = [isc.visible_rows(c, chip, T.NUM_CHIPS, T.CHIP_BLOCK, T.AGENTX_ROWS) for c in contexts]
        row = {"case": name, "chip": chip, "visible_rows": rows, "key_bytes": sum(rows) * 136}
        for variant in ("all", "stream_only"):
            mode, ablate = T.VARIANTS[variant]
            scan = T.build(mesh_device, 8, T.AGENTX_ROWS, mode, keys_tensor, ablate=ablate)
            scan.set_query(qt, s)
            scan.set_contexts(contexts)
            row[variant + "_us"] = {
                calls: round(1e3 * tracing.traced_ms(mesh_device, lambda: scan(), calls=calls)["replay_ms"], 1)
                for calls in T.AGENTX_CALLS
            }
        logger.info("HY4_SCAN contexts " + json.dumps(row))
