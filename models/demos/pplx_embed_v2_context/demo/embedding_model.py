# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side wrapper with HF `PplxContextualModel`'s public API, running the model on device.

    embedder = TtPplxContextualEmbedder(device)
    chunk_embeddings = embedder.encode(documents, normalize_embeddings=True)       # contextual
    query_embeddings = embedder.encode_queries(queries, normalize_embeddings=True)
    flat = embedder.encode([[c] for doc in documents for c in doc])                 # non-contextual
    bands = embedder.encode_images([page], chunks=8, min_pixels=16384, max_pixels=1800000)

Signatures, argument checks, batching and return shapes follow HF (`encode`, `encode_queries`,
`encode_images` in modeling_pplx_contextual.py): one (chunk_count, 1024) array per document,
(1, 1024) per query, (bands, 1024) per image; int8 values as float32; numpy unless
convert_to_numpy=False. Input preparation is HF's own code: `PplxContextualModel.prepare_inputs` and
`prepare_images` run unchanged (loaded from the checkpoint's remote code) on a small object that
carries the attributes they read (config, tokenizer, image processor), without loading HF weights.
Everything from token embedding to the quantized (and normalized) vectors runs on device
(tt/model.py); only the final embeddings are read back.
"""

from __future__ import annotations

import os
import time
from typing import Any, Literal

import numpy as np
import torch
from tqdm.auto import tqdm

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import HF_MODEL_ID, HF_REVISION
from models.demos.pplx_embed_v2_context.tt.model import PplxContextualModelTT

# ttnn.open_device kwargs that the bench (tests/perf/bench.py) and the other tools open the device with. The text
# forward runs as a metal trace (tt/model.py); its command buffers live in the trace region.
DEVICE_PARAMS = {"trace_region_size": 256 * 1024 * 1024}
FAST_ROWS = 16384  # images x padded length up to which the text layers take their fast path

# Kernel-config ring. Every program's binaries / runtime args / CB configs are staged in a per-core ring between
# the KERNEL_CONFIG base and the allocator's L1 base (69 KB default on Blackhole). With that default the GDN
# recurrence program's config does not fit next to the conv program's, so dispatch waited ~12 us before each
# recurrence. worker_l1_size = (L1 end - KERNEL_CONFIG base) - ring, where 1530944 is
# ttnn.device.get_max_worker_l1_unreserved_size() on Blackhole. A 101 KB ring (32 KB less allocatable L1 per core)
# gives B8 -50 us, B16 -0.08 ms. PPLX_RING_KB=69 restores the default.
_RING_KB = int(os.environ.get("PPLX_RING_KB", "101"))
if _RING_KB > 69:
    DEVICE_PARAMS["worker_l1_size"] = (1530944 - _RING_KB * 1024) // 64 * 64


if os.environ.get("PPLX_CQS", "2") == "2":
    DEVICE_PARAMS["num_command_queues"] = 2


def image_groups(features: dict) -> list[dict]:
    """Splits a call with more rows than FAST_ROWS into equal groups of images, as large as fit. Images of different
    sizes and numbers without such a group stay one call: every change of shape would replace the captured trace."""
    n, length = features["input_ids"].shape
    grid, rows = features["image_grid_thw"], -(-length // 32) * 32
    if n * rows <= FAST_ROWS or not bool((grid == grid[0]).all()):
        return [features]
    size = max((s for s in range(2, n) if n % s == 0 and s * rows <= FAST_ROWS), default=n)
    # position_ids is [3, images, length]; pixel_values has the patches of all images in dim 0
    parts = {k: v.chunk(n // size, dim=1 if k == "position_ids" else 0) for k, v in features.items()}
    return [{k: v[i] for k, v in parts.items()} for i in range(n // size)]


class HFInputPrep:
    """Runs HF's `prepare_inputs` / `prepare_images` (unchanged) without the HF model weights."""

    def __init__(self, model_id: str = HF_MODEL_ID, revision: str = HF_REVISION):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        self._hf_class = get_class_from_dynamic_module(
            "modeling_pplx_contextual.PplxContextualModel", model_id, revision=revision
        )
        self.config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, config=self.config, revision=revision, padding_side="right"
        )
        self._image_processor = None  # created by prepare_images on first use (HF behaviour)

    def prepare_inputs(self, documents: list[list[str]], task: str = "document") -> dict[str, torch.Tensor]:
        return self._hf_class.prepare_inputs(self, documents, task)

    def prepare_images(self, images, **kwargs) -> dict[str, torch.Tensor]:
        return self._hf_class.prepare_images(self, images, **kwargs)


class TtPplxContextualEmbedder:
    def __init__(self, device, model: PplxContextualModelTT | None = None, with_vision: bool = True, **model_kwargs):
        self.device = device
        self.model = model or PplxContextualModelTT.from_pretrained(device, with_vision=with_vision, **model_kwargs)
        self.inputs = HFInputPrep()
        self.last_device_seconds = 0.0  # forward + readback time of the last call (sum over batches)

    # ---- shared runner -------------------------------------------------------------------------
    def run_features(
        self, features: dict, task: str, normalize: bool = False, return_projected: bool = False
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """One device forward on HF-prepared features -> per-row vectors (and projected floats). Large image calls
        run in groups (image_groups)."""
        groups = image_groups(features) if task == "image" else [features]
        if len(groups) > 1:
            parts = [self.run_features(g, task, normalize, return_projected) for g in groups]
            return tuple(sum(p, []) for p in zip(*parts)) if return_projected else sum(parts, [])
        inputs = self.model.prepare(features, "image" if task == "image" else task)
        t0 = time.perf_counter()
        out = self.model(inputs, normalize=normalize, return_projected=return_projected, borrow=True)
        vec_t, proj_t = out if return_projected else (out, None)
        vectors = self.model.to_torch(vec_t, inputs)  # waits for the device
        self.last_device_seconds += time.perf_counter() - t0
        self.model.free_output(vec_t)
        projected = None
        if proj_t is not None:
            projected = self.model.to_torch(proj_t, inputs)
            self.model.free_output(proj_t)
        inputs.deallocate()
        return (vectors, projected) if return_projected else vectors

    def _run(self, features, task, normalize, return_projected):
        if return_projected:
            return self.run_features(features, task, normalize, return_projected=True)
        return self.run_features(features, task, normalize), []

    @staticmethod
    def _finish(rows: list[torch.Tensor], convert_to_numpy: bool):
        return [row.numpy() for row in rows] if convert_to_numpy else rows

    # ---- HF API ----------------------------------------------------------------------------------
    def encode(
        self,
        documents: list[list[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        device: str | None = None,
        normalize_embeddings: bool = False,
        convert_to_numpy: bool = True,
        quantization: Literal["int8"] = "int8",
        *,
        task: Literal["query", "document"] = "document",
        return_projected: bool = False,
    ) -> list[np.ndarray] | list[torch.Tensor]:
        """One (chunk_count, 1024) array per document (HF `encode`). `device` must be None (the model
        lives on the TT device given at construction). return_projected=True (not in HF) also returns
        the unquantized projected float vectors: (embeddings, projected)."""
        if not isinstance(documents, list) or any(
            not isinstance(row, list) or any(not isinstance(text, str) for text in row) for row in documents
        ):
            raise TypeError("Expected a list of documents, each a list of text chunks")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if task not in ("query", "document"):
            raise ValueError(f"Unsupported task: {task}")
        if quantization != "int8":
            raise ValueError(f"Unsupported quantization: {quantization}")
        if device is not None:
            raise ValueError("device must be None: the model runs on the TT device given at construction")
        self.last_device_seconds = 0.0
        rows, projected = [], []
        for start in tqdm(range(0, len(documents), batch_size), disable=not show_progress_bar):
            batch = documents[start : start + batch_size]
            features = self.inputs.prepare_inputs(batch, task)
            vec, proj = self._run(features, task, normalize_embeddings, return_projected)
            rows.extend(vec)
            projected.extend(proj)
        out = self._finish(rows, convert_to_numpy)
        return (out, projected) if return_projected else out

    def encode_queries(self, queries: list[list[str]], **kwargs: Any) -> list[np.ndarray] | list[torch.Tensor]:
        """Encode singleton query rows with the checkpoint's query prefix (HF `encode_queries`)."""
        return self.encode(queries, task="query", **kwargs)

    def encode_images(
        self,
        images: list,
        batch_size: int = 1,
        show_progress_bar: bool = False,
        device: str | None = None,
        normalize_embeddings: bool = False,
        convert_to_numpy: bool = True,
        quantization: Literal["int8"] = "int8",
        *,
        chunks: int = 8,
        min_pixels: int = 16384,
        max_pixels: int = 1800000,
        return_projected: bool = False,
    ) -> list[np.ndarray] | list[torch.Tensor]:
        """One quantized vector per nonempty row band of each image (HF `encode_images`)."""
        if batch_size < 1 or quantization != "int8":
            raise ValueError("Expected positive batch_size and int8 quantization")
        if device is not None:
            raise ValueError("device must be None: the model runs on the TT device given at construction")
        self.last_device_seconds = 0.0
        rows, projected = [], []
        for start in tqdm(range(0, len(images), batch_size), disable=not show_progress_bar):
            features = self.inputs.prepare_images(
                images[start : start + batch_size], chunks=chunks, min_pixels=min_pixels, max_pixels=max_pixels
            )
            vec, proj = self._run(features, "image", normalize_embeddings, return_projected)
            rows.extend(vec)
            projected.extend(proj)
        out = self._finish(rows, convert_to_numpy)
        return (out, projected) if return_projected else out
