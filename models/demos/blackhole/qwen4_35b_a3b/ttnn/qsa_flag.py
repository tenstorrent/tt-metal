# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa P2: opt-in fast QSA chain for ``QsaShard`` (default OFF; every variant has its own lone-smoke + PCC record in b2/b2-qsa/RESULT.md).

``QWEN4_QSA_FAST=1``: ``idx_tail`` (index_tail4: norm / RoPE / ring / pool / compressed row in one program), ``sel_pipe`` (selection_row_pipe),
``post_tiles=2`` (post_attention on 32 cores), ``seg_mask`` (length mask applied by segment_rows, no separate add) and ``mt_live`` (main_tail writes only
the live lanes' non-zero bytes into a persistent zero-initialised sparse query).
``QWEN4_QSA_SDPA_FID=HiFi2`` (default HiFi4): sparse_sdpa math fidelity (-3 us per layer, attn PCC -2e-5).
``QWEN4_QSA_KSPLIT=1`` (default OFF; F-QSA a): sparse_sdpa K-split (ksplit.py: 544-wide KV row with a ones column, sink merge folded into post_attention);
``QWEN4_QSA_KSPLIT_K`` overrides the per-lane-count K table.  Off = the chain options and every plain token are unchanged.
"""

import os

ENV, ENV_FID, ENV_KSPLIT = "QWEN4_QSA_FAST", "QWEN4_QSA_SDPA_FID", "QWEN4_QSA_KSPLIT"


def chain_options() -> dict:
    opts = {}
    if (
        os.environ.get(ENV, "1") == "1"
    ):  # coordinator: FAST set default ON (D-26, bit-identical, no new sync); QWEN4_QSA_FAST=0 = old chain
        opts.update(idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True)
    if os.environ.get(ENV_KSPLIT, "0") == "1":
        opts["ksplit"] = True
    if os.environ.get(ENV_FID):
        opts["fid_sdpa"] = os.environ[ENV_FID]
    return opts
