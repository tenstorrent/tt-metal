# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the S512 prefill harness (bench_prefill.py) and accuracy gate (gate_prefill.py).

Both scripts run the same inputs through the same model build, so a perf number and a gate result
for one (config, shape, path) refer to the same forward.

Inputs (query task, ISL 512, every row 512 wide):
  rows      real text: the corpus of reference/hf_reference.py (_corpus_text: the model card plus
            the repo's tech_reports/*.md), tokenized once; row b is the query prefix token followed by
            corpus tokens starting at b * ROW_STRIDE (rows do not overlap).
  full      every row has 512 valid tokens (attention mask all ones; the model's unmasked path).
  padded    row b has padded_lengths(B)[b] valid tokens, right-padded to 512 with the tokenizer's
            pad id (the masked path: GDN token mask and attention key bias are active). The lengths
            are drawn once from a fixed seed, uniform in [64, 512]; B8 and B16 use the first 8 / 16
            of the B32 lengths, so they are the same in every run.

Configs: CONFIGS maps a name to a zero-argument factory returning a PrecisionConfig. "default" is
the bring-up default (PrecisionConfig()). Later iterations add named entries here; the default entry
never changes.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig
from models.demos.pplx_embed_v2_context.tt.fast_config import fast_s512

SEQ_LEN = 512
BATCH_SIZES = (8, 16, 32)
PATHS = ("full", "padded")
TRACE_REGION_SIZE = 300_000_000
ROW_STRIDE = 1031  # corpus tokens between row starts (> SEQ_LEN, so rows are disjoint text)
PAD_SEED = 20261203
PAD_MIN, PAD_MAX = 64, 512

CONFIGS = {
    "default": lambda: PrecisionConfig(),
    "fast": fast_s512,
}


def precision_for(name: str) -> PrecisionConfig:
    if name not in CONFIGS:
        raise KeyError(f"unknown config {name!r}; known: {sorted(CONFIGS)}")
    return CONFIGS[name]()


def shape_id(batch: int, path: str) -> str:
    return f"b{batch}_s{SEQ_LEN}_{path}"


def padded_lengths(batch: int) -> list[int]:
    """Valid tokens per row (incl. the query prefix) for the padded path; fixed by PAD_SEED."""
    g = torch.Generator().manual_seed(PAD_SEED)
    lens = torch.randint(PAD_MIN, PAD_MAX + 1, (max(BATCH_SIZES),), generator=g).tolist()
    return lens[:batch]


_TOKENS = {}


def _corpus_tokens() -> tuple[list[int], int, int]:
    """(corpus token ids, query prefix id, pad id), tokenized once per process."""
    if not _TOKENS:
        from transformers import AutoConfig

        from models.demos.pplx_embed_v2_context.reference.hf_reference import _corpus_text, load_tokenizer
        from models.demos.pplx_embed_v2_context.tt.config import HF_MODEL_ID, HF_REVISION

        tok = load_tokenizer()
        cfg = AutoConfig.from_pretrained(HF_MODEL_ID, revision=HF_REVISION, trust_remote_code=True)
        ids = tok(_corpus_text(), add_special_tokens=False, split_special_tokens=True)["input_ids"]
        _TOKENS["ids"] = ids
        _TOKENS["prefix"] = int(tok.convert_tokens_to_ids(cfg.query_prefix))
        _TOKENS["pad"] = int(tok.pad_token_id)
    return _TOKENS["ids"], _TOKENS["prefix"], _TOKENS["pad"]


def make_features(batch: int, path: str) -> dict:
    """HF-style query features {input_ids [B, 512], attention_mask [B, 512], chunk_mask [B, 1]}, the
    same layout HF `prepare_inputs(queries, "query")` returns (prefix token first, right padding)."""
    if path not in PATHS:
        raise ValueError(f"unknown path {path!r}")
    ids, prefix, pad = _corpus_tokens()
    need = ROW_STRIDE * batch + SEQ_LEN
    if len(ids) < need:
        raise ValueError(f"corpus has {len(ids)} tokens, need {need}")
    lens = [SEQ_LEN] * batch if path == "full" else padded_lengths(batch)
    input_ids = torch.full((batch, SEQ_LEN), pad, dtype=torch.long)
    mask = torch.zeros(batch, SEQ_LEN, dtype=torch.long)
    for b, n in enumerate(lens):
        start = b * ROW_STRIDE
        input_ids[b, 0] = prefix
        input_ids[b, 1:n] = torch.tensor(ids[start : start + n - 1])
        mask[b, :n] = 1
    return {"input_ids": input_ids, "attention_mask": mask, "chunk_mask": torch.ones(batch, 1, dtype=torch.bool)}


def open_device(trace_region_size: int = TRACE_REGION_SIZE, kernel_config_bytes: int = 0):
    """kernel_config_bytes > 0: size the Tensix kernel config buffer to about that many bytes by
    shrinking worker L1 (buffer = max worker L1 - worker_l1_size; the default buffer is 70688 B on
    this P150a). Profile mode only: profiler zones grow chunk_gated_delta_rule's kernel text past the
    default buffer. Timing and gate runs use the default."""
    if kernel_config_bytes:
        return ttnn.open_device(
            device_id=0,
            l1_small_size=0,
            trace_region_size=trace_region_size,
            dispatch_core_config=ttnn.DispatchCoreConfig(),
            worker_l1_size=ttnn._ttnn.device.get_max_worker_l1_unreserved_size() - kernel_config_bytes,
        )
    return ttnn.open_device(device_id=0, l1_small_size=0, trace_region_size=trace_region_size, num_command_queues=1)


def build_model(device, config_name: str):
    from models.demos.pplx_embed_v2_context.tt.model import PplxContextualModelTT

    return PplxContextualModelTT.from_pretrained(device, precision=precision_for(config_name), with_vision=False)
