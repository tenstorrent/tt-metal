# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``vllm_trace.VllmTrace`` on a tiny synthetic trace: rows read across shard boundaries equal the stream's (a shifted
read would feed and score the same wrong rows, unseen by any bar), only the prompt's rows are served, and another
layout is refused. CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from models.demos.common.prefill.long_context_accuracy.fp64_golden import GoldenMismatch
from models.demos.common.prefill.long_context_accuracy.vllm_trace import VllmTrace

PROMPT, ROWS = 8, 10  # (2 decode rows after the prompt)
STREAMS = {
    "x": torch.arange(ROWS * 3, dtype=torch.float32).reshape(ROWS, 3).to(torch.bfloat16),
    "ids": torch.arange(ROWS * 2, dtype=torch.int32).reshape(ROWS, 2),
}


def _write_trace(path: Path, layout: str = "chunked_group_a_v1") -> None:
    index = {}
    for name, value in STREAMS.items():
        chunks = []
        for lo, hi in ((0, 3), (3, 6), (6, ROWS)):
            rel = f"{name}/rows_{lo:08d}_{hi:08d}.safetensors"
            (path / name).mkdir(parents=True, exist_ok=True)
            save_file({name: value[lo:hi].contiguous()}, str(path / rel))
            chunks.append({"row_start": lo, "row_end": hi, "path": rel})
        index[name] = {"row_count": ROWS, "dtype": "x", "shape_tail": list(value.shape[1:]), "chunks": chunks}
    (path / "index.json").write_text(json.dumps({"layout": layout, "format_version": 1, "tensor_streams": index}))
    metadata = {"n_prompt_tokens": PROMPT, "model_id": "/models/Kimi-K3.1-Pro", "token_ids": list(range(100, 110))}
    (path / "metadata.json").write_text(json.dumps(metadata))


def test_rows_across_shards_and_the_prompt_only(tmp_path: Path, expect_error) -> None:
    _write_trace(tmp_path / "t")
    trace = VllmTrace.open("t", root=tmp_path)
    assert trace.rows == PROMPT and trace.identity["model"] == "Kimi-K3.1-Pro"
    got = trace.read_rows(["x", "ids"], 2, 7)
    assert torch.equal(got["x"], STREAMS["x"][2:7]) and torch.equal(got["ids"], STREAMS["ids"][2:7])
    assert torch.equal(trace.token_ids(), torch.arange(100, 108))
    with expect_error(ValueError, "not inside"):
        trace.read_rows(["x"], 6, 9)  # (rows 8, 9 are decode steps)


def test_another_layout_is_refused(tmp_path: Path, expect_error) -> None:
    _write_trace(tmp_path / "t", layout="chunked_group_b_v1")
    with expect_error(GoldenMismatch, "producer"):
        VllmTrace.open("t", root=tmp_path)
