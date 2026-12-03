# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""BoardEngine on the SIMULATED mesh, for a dry run of a server life without a board.

On the simulated mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH) PrefillDecodeModel builds no prefill stack and takes the
workbench from its caller (``stores=``), and no shared expert tensors are loaded: ``generator_vllm_board.py`` does
that for ``vllm serve`` on the mock. This is the same for the standalone server:

    HY4_SERVE_MOCK=1 HY4_ENGINE_CLASS=models.experimental.hy4_preview.fused.serve.mock_engine:MockBoardEngine \
        serve_engine_board.sh <log-name> <port> --engine-arg layers=6 --engine-arg max_positions=131072 \
        --engine-arg pool_frames=96 ...

Every program of the model is compiled and its resources are checked; nothing executes, so the tokens a pass returns
mean nothing: a dry run shows that the launch, the server, the loop and the driver's steps hold together, no text.
It refuses to open the board.
"""

from __future__ import annotations

import os

from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine


class MockBoardEngine(BoardEngine):
    @classmethod
    def open(cls, **kwargs) -> "MockBoardEngine":
        from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel
        from models.experimental.hy4_preview.fused.serve.generator_vllm_board import mock_bench, on_mock

        assert (
            on_mock()
        ), "MockBoardEngine is for the simulated mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH); the board: BoardEngine"

        class OnTheMock(PrefillDecodeModel):
            def __init__(self, mesh_device, **kw):
                draft = kw.get("draft_steps") is not None
                level = int(os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1" and draft)
                kw.setdefault("stores", mock_bench(mesh_device, int(kw.get("layers", 78)), kw["max_positions"], level))
                kw["shared_layers"] = ()  # (the mock loads no shared expert tensors)
                super().__init__(mesh_device, **kw)

        return cls._built(OnTheMock.open, kwargs)
