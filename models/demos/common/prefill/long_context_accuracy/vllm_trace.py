# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``VllmTrace``: a vLLM debug trace read in place as a long-context case's reference (``run.run_case``).

A GPU trace is not an FP64 golden and is not in the golden registry: it is the serving stack's own result, so a case
teacher-fed from it measures the device against the GPU, not against exact arithmetic. It is read through the golden
reader interface (``Fp64Golden``: ``rows``, ``require``, ``read_rows``) so the shared runner, Blocks and scorers apply
unchanged. ``VllmTrace.open(trace_id)`` opens ``<root>/<trace_id>`` (root ``$TT_VLLM_TRACE_ROOT``, else
``DEFAULT_ROOT``); nothing is copied.

Layout ``chunked_group_a_v1`` (``index.json``, ``metadata.json``): each stream a directory of safetensors row shards,
``index.json``'s ``tensor_streams[name]`` listing them (``row_start``, ``row_end``, ``path``) with the stream's dtype
and trailing shape. A stream's rows are token positions, the prompt's first, then the decode steps'; the reader serves
the prompt rows ``[0, n_prompt_tokens)`` only. The synthesized manifest: ``golden_id`` the trace id, ``producer``
``PRODUCER`` at the layout's ``format_version``, ``identity`` the model (the checkpoint directory name the tracer
loaded, ``metadata.json model_id``), the tracer's commit and the prompt's token source, ``weights_sha256`` empty (the
trace records no weight digest), and every stream as a ``row`` product.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from models.demos.common.prefill.long_context_accuracy.fp64_golden import Fp64Golden, GoldenNotFound, trace_token_source

ROOT_ENV = "TT_VLLM_TRACE_ROOT"
DEFAULT_ROOT = Path("/mnt/weka/model-weights/llm/ref-data/debug_traces")
PRODUCER = "vllm_trace chunked_group_a_v1"  # (the layout this reader reads, version 1)


def trace_root() -> Path:
    """The trace root: ``$TT_VLLM_TRACE_ROOT``, else ``DEFAULT_ROOT``."""
    return Path(os.environ.get(ROOT_ENV) or DEFAULT_ROOT)


class VllmTrace(Fp64Golden):
    """A ``chunked_group_a_v1`` vLLM trace's prompt rows as a reference (module docstring)."""

    producer = PRODUCER
    producer_version = 1

    @classmethod
    def open(cls, golden_id: str, root: Path | None = None) -> VllmTrace:
        """The trace ``<root>/<golden_id>`` (``golden_id`` its path under the root). Raises ``GoldenNotFound``
        without its ``index.json`` / ``metadata.json``, ``GoldenMismatch`` for another layout or format version."""
        path = Path(root or trace_root()) / golden_id
        if not ((path / "index.json").is_file() and (path / "metadata.json").is_file()):
            raise GoldenNotFound(f"no vLLM trace {golden_id!r}: {path} lacks index.json or metadata.json")
        index = json.loads((path / "index.json").read_text())
        metadata = json.loads((path / "metadata.json").read_text())
        rows = int(metadata["n_prompt_tokens"])
        manifest = {
            "golden_id": golden_id,
            "producer": f"vllm_trace {index.get('layout')}",
            "producer_version": index.get("format_version"),
            "identity": {
                "model": Path(metadata["model_id"]).name,
                "trace_commit": metadata.get("trace_commit"),
                **trace_token_source(path, rows),
                "weights_sha256": {},
            },
            "rows": rows,
            "products": {
                name: {"kind": "row", "dtype": stream["dtype"], "shape": list(stream["shape_tail"])}
                for name, stream in index["tensor_streams"].items()
            },
            "shards": {name: stream["chunks"] for name, stream in index["tensor_streams"].items()},
        }
        trace = cls(path, manifest)
        trace.require()
        return trace

    def token_ids(self) -> torch.Tensor:
        """The prompt's ``rows`` token ids (int64, 1-D), from ``metadata.json``."""
        ids = json.loads((self.path / "metadata.json").read_text())["token_ids"][: self.rows]
        return torch.tensor(ids, dtype=torch.int64)

    def _read_rows(self, names: list[str], start: int, end: int) -> dict[str, torch.Tensor]:
        out = {}
        for name in names:
            parts = []
            for shard in self.manifest["shards"][name]:
                lo, hi = shard["row_start"], shard["row_end"]
                if hi <= start or lo >= end:
                    continue
                with safe_open(str(self.path / shard["path"]), framework="pt") as handle:
                    parts.append(handle.get_slice(name)[max(start, lo) - lo : min(end, hi) - lo])
            rows = torch.cat(parts) if parts else torch.empty(0)
            if rows.shape[0] != end - start:
                raise ValueError(
                    f"trace {self.golden_id}: {name}'s shards hold {rows.shape[0]} of rows [{start}, {end})"
                )
            out[name] = rows
        return out
