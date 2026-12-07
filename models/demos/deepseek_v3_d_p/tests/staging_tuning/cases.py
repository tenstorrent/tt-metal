# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Op-alone staging cases: one chip's sparse_sdpa call from a captured top-k dump.

A case is a dict with at least ``name``, ``model`` (a key of MODELS), ``dump`` (a top-k safetensors file of the capture
tool: key ``topk``, uint32 [chunk, topk], natural KV positions, 0xFFFFFFFF tails) and ``chip``; optionally ``modes``
("off,auto,<N>,...") and ``kv_rows`` (default: the capture manifest's ``max_seq_len``, the model's cache length).
The oqie.9 case files (``{"cases": [...]}``) are read as they are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from models.demos.deepseek_v3_d_p.tests.staging_tuning.replica import MAX_STAGED_BLOCKS, OpShape

TOPK = 2048
K_CHUNK = 256  # the model's scaled-FP8 k_chunk (mla.py: 256 when it divides TOPK)
ROWS_PER_CHIP = 160  # a 5120-token chunk over the 8x4 mesh's 32 chips


@dataclass(frozen=True)
class ModelCall:
    """The sparse_sdpa call of one model role on one chip: heads after the head-to-sequence reshard and the worker
    grid (cols x rows from core (0, 0)). q and the output sit in L1, as the model places them."""

    heads: int
    grid_cols: int
    grid_rows: int

    @property
    def num_cores(self) -> int:
        return self.grid_cols * self.grid_rows


MODELS = {
    "k31": ModelCall(heads=96, grid_cols=12, grid_rows=10),  # Kimi K3.1 DSA layers: the whole 120-core grid
    "glm53": ModelCall(heads=64, grid_cols=8, grid_rows=10),  # GLM-5.3 full layers beside the pre-send: 80 cores
}


def load_cases(path: str | Path) -> list[dict]:
    """The cases of a case file: {"cases": [...]}, a list of cases, or one case."""
    data = json.loads(Path(path).read_text())
    cases = data["cases"] if isinstance(data, dict) and "cases" in data else data
    cases = cases if isinstance(cases, list) else [cases]
    for case in cases:
        missing = {"name", "model", "dump", "chip"} - set(case)
        assert not missing, f"case {case.get('name')} lacks {sorted(missing)}"
        assert case["model"] in MODELS, f"case {case['name']}: unknown model {case['model']} (known: {list(MODELS)})"
    return cases


def parse_modes(modes: str) -> list[str]:
    """'off,auto,0,4' -> ['off', 'auto', '0', '4']; a forced count is a non-negative integer."""
    out = [m.strip() for m in modes.split(",") if m.strip()]
    for m in out:
        assert m in ("off", "auto") or m.isdigit(), f"mode {m!r}: off, auto or a block count"
        assert not m.isdigit() or int(m) <= MAX_STAGED_BLOCKS, f"mode {m!r}: at most {MAX_STAGED_BLOCKS} blocks"
    assert len(set(out)) == len(out), f"repeated modes in {modes!r}"
    return out


def manifest_of(dump: str | Path) -> dict:
    """The capture manifest beside a dump (<prompt>/manifest.json for <prompt>/topk/<file>)."""
    return json.loads((Path(dump).parent.parent / "manifest.json").read_text())


def chip_indices(dump: str | Path, chip: int) -> np.ndarray:
    """Chip `chip`'s query rows of a dump: rows chip * 160 .. + 160 (the indexer's sequence shards over SP then TP of
    the 8x4 mesh, so chip = sp * 4 + tp in row-major mesh order)."""
    from safetensors.numpy import load_file

    topk = load_file(str(dump))["topk"]
    assert topk.dtype == np.uint32 and topk.shape[1] == TOPK, f"{dump}: topk {topk.dtype} {topk.shape}"
    rows = topk[chip * ROWS_PER_CHIP : (chip + 1) * ROWS_PER_CHIP]
    assert rows.shape[0] == ROWS_PER_CHIP, f"{dump} has no chip {chip}"
    return np.ascontiguousarray(rows)


def op_shape(case: dict) -> OpShape:
    call = MODELS[case["model"]]
    kv_rows = int(case.get("kv_rows") or manifest_of(case["dump"])["max_seq_len"])
    return OpShape(H=call.heads, S=ROWS_PER_CHIP, topk=TOPK, k_chunk=K_CHUNK, num_cores=call.num_cores, kv_rows=kv_rows)
