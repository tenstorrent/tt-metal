# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What P1 of a shared-indexer layer leaves at its consumers on every chip, as digests in a file, so that two forms
of P1 (two jobs) can be compared piece by piece: the query hub's q_a row (Xa's q_a of the 32 chips), its lane
landing (the statistic tiles), the append core's pool landing (the 18 latent tile columns) and the 8 merge cores'
query landings (X3: the absorbed queries, i.e. what the query group made of q_a and the lane sums).

    HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 HY4_PIECES_KEEP=<file> pytest <this file>     (the mock: compiles and steps)

The model is fed its golden's tokens from position 0 on 8 rows of different texts: a plain step, then a step run
program by program; after the P1 of every shared layer the arena of every chip is read. Lines start with HY4_PIECES."""

import hashlib
import os

import torch
from loguru import logger

from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

KEEP = os.environ.get("HY4_PIECES_KEEP", "")


def test_p1_pieces():
    text = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    feeds = [text[37 * r :] for r in range(ROWS)]
    model = DM.DecodeModel.open(layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT)
    st = model.st
    try:
        model.step([feeds[r][0] for r in range(ROWS)], [0] * ROWS)
        shared = {f"p1[{state.key}]": state for state in st.layers[: model.layers] if not state.full}
        digests = {}

        def after(name):
            if name not in shared or is_mock():
                return
            a = st._set_of(shared[name])
            lay = a.lay
            for coord in st.topo.chips:
                image = a.read_arena(coord)
                pieces = {
                    "q_a at the query hub": (A.QUERY_HUB, lay.q_x, A.P.Q_A_TILES * lay.row_tile),
                    "lane landing": (A.QUERY_HUB, lay.q_lanes, (A.CHIPS // 4) * A.STAT_PAGE),
                    "pool landing": (A.APPEND, lay.ap_raw, A.AP_TILES * lay.row_tile),
                }
                for g, core in enumerate(A.MERGE):
                    pieces[f"queries of group {g}"] = (core, lay.m_query, 4 * lay.query_out)
                for piece, (core, offset, nbytes) in pieces.items():
                    raw = bytes(a.arena_bytes(image, core, offset, nbytes))
                    digests[(name, tuple(coord), piece)] = (hashlib.sha1(raw).hexdigest(), sum(raw) != 0)

        ids = model.step_probed([feeds[r][1] for r in range(ROWS)], [1] * ROWS, after)
        if is_mock():
            logger.info(f"HY4_PIECES [{TD.LAYERS} layers]: compiled and stepped on the mock; shared layers {sorted(shared)}")
            return
        status = model.status()
        zero = sorted({k[2] for k, v in digests.items() if not v[1]})
        logger.info(
            f"HY4_PIECES [{TD.LAYERS} layers]: {len(digests)} pieces of {len(shared)} shared layers on "
            f"{len(st.topo.chips)} chips; pieces that are all zero somewhere: {zero or 'none'}; tokens out "
            f"{[int(v) for v in ids]}; status {status or 'at rest'}"
        )
        assert not status, status
        if KEEP:
            torch.save({"digests": digests, "ids": [int(v) for v in ids]}, KEEP)
    finally:
        model.close()
