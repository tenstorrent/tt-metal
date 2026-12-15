# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scratch probe: the 1M-suffix prefill rate, the last ~98K tokens of a ~1M-token document after its prefix.

llm_perf's suffix figure is the rate of the last 98,304 tokens of a 1,048,576-token prompt with the rest cached. Here
one user at depth 1,049,600 (the kept runtime: online expert swaps and replicas, window-only sliding cache) prefills
ERGO_DOC_1M chunk by chunk; the suffix starts at the first chunk start at or past n_tokens - 98,304. The device is
synchronized only before and after the suffix, as a serving run would enqueue back to back, so the rate is suffix
tokens over suffix wall time, the moved-back last chunk (serving's position limit) included. The prefix is timed the
same way, and both go to doc-suffix.json.
"""

import json
import time
from pathlib import Path

import pytest
import ttnn
from loguru import logger

from models.demos.common.prefill.adapter import get_adapter
from models.demos.ergo_d_p.tests.common import CHUNK_SIZE, DEVICE_PARAMS, MESH_SHAPE
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import DOC, MAX_POSITIONS, RESULTS, _chunk, _dram, _runtime
from models.demos.ergo_d_p.tests.test_ergo_users_probe import _params

DEPTH = 1_049_600
SUFFIX_TOKENS = 98_304


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(3600)
def test_doc_suffix_rate(mesh_device, device_params):
    assert DOC, "ERGO_DOC_1M names the document"
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, DEPTH, 1)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    runtime.compile(kv)
    ids = json.loads(Path(DOC).read_text())["ids"]
    n_tok = len(ids)
    last_start = MAX_POSITIONS - CHUNK_SIZE
    starts = list(range(0, n_tok, CHUNK_SIZE))
    split = next(i for i, s in enumerate(starts) if s >= n_tok - SUFFIX_TOKENS)
    walls = []
    for part in (starts[:split], starts[split:]):
        ttnn.synchronize_device(mesh_device)
        t = time.perf_counter()
        for start in part:
            end = min(start + CHUNK_SIZE, n_tok)
            begin = min(start, last_start)
            out = _chunk(runtime, ids[begin:end], begin, end, 0, kv)
            if out is not None:
                out.deallocate(True)
        ttnn.synchronize_device(mesh_device)
        walls.append(time.perf_counter() - t)
    prefix_tokens, suffix_tokens = starts[split], n_tok - starts[split]
    row = {
        "tokens": n_tok,
        "suffix_start": starts[split],
        "suffix_tokens": suffix_tokens,
        "suffix_chunks": len(starts) - split,
        "suffix_s": round(walls[1], 3),
        "suffix_tok_s": round(suffix_tokens / walls[1], 1),
        "prefix_s": round(walls[0], 3),
        "prefix_tok_s": round(prefix_tokens / walls[0], 1),
        "suffix_ms_per_chunk": round(walls[1] * 1e3 / (len(starts) - split), 1),
        "dram": _dram(mesh_device),
    }
    logger.info(f"[ergo-suffix] {row}")
    (RESULTS / "doc-suffix.json").write_text(json.dumps(row, indent=1))
