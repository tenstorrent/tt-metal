# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline GLM-5.4 component reference for the 5.3 MTP schedules.

The same seeded BF16 operands drive the isolated component checks on both machines.
Only the end-to-end golden uses the real trunk and a greedy lookahead.
"""

import json
import os
from pathlib import Path

import torch

from models.demos.common.prefill.long_context_accuracy import fp64_golden as registry
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
from models.demos.deepseek_v3_d_p.reference.glm_5_4.fp64 import decoder, mtp_projection
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import identity
from models.demos.deepseek_v3_d_p.tests.mtp_prefill.predictor_reference import predictor_inputs

ROWS = 11520
VOCAB = 15360 + 32
LEVELS = 4
SEED = 11


def component_inputs(hidden: int):
    return predictor_inputs(hidden, VOCAB, ROWS, LEVELS, SEED)


def release() -> tuple[GLM54Checkpoint, Path, Path]:
    cp = GLM54Checkpoint(os.environ["GLM54_HF_MODEL"])
    cache = Path(os.environ["TT_GLM54_PREFILL_TTNN_CACHE"]) / "glm_5_4_bh_32dev" / "8x4"
    source = json.loads((cache / "source.json").read_text())
    cp.assert_generation(source)
    digest = identity(source, torch.arange(ROWS), retain_prefix=False)["weights_sha256"]["checkpoint"]
    path = registry.golden_root() / f"glm54-component-{digest}-v1-{ROWS}-{LEVELS}-{SEED}.pt"
    return cp, cache / "mtp", path


def load_components() -> dict:
    _, _, path = release()
    ref = torch.load(path, weights_only=True, mmap=True)
    if set(ref) != {"x", "out", "normed", "index_k", "kvpe"} or any(v.dtype != torch.float64 for v in ref.values()):
        raise ValueError(f"invalid GLM-5.4 component file {path}")
    return ref


@torch.inference_mode()
def main() -> None:
    from datetime import datetime, timezone

    cp, _, path = release()
    cfg = cp.text_config(ROWS)
    print(datetime.now(timezone.utc), "loading layer 78", flush=True)
    layer = cp.layer(cfg.num_hidden_layers, dtype=torch.float64)
    weights = cp.mtp_weights(dtype=torch.float64)
    table, hidden, ids = component_inputs(cfg.hidden_size)
    selected = None
    result = {k: [] for k in ("x", "out", "normed", "kvpe")}
    for k in range(LEVELS):
        print(datetime.now(timezone.utc), "level", k + 1, flush=True)
        e = table[ids[k + 1 : k + 1 + ROWS]]
        x = mtp_projection(cfg, weights, e.double(), hidden.double())
        out, kv, keys, selected = decoder(cfg, layer, x, shared=selected)
        hidden = rms_norm(out, weights["shared_head_norm"], cfg.rms_norm_eps)
        for name, data in (("x", x), ("out", out), ("normed", hidden), ("kvpe", kv)):
            result[name].append(data)
        if k == 0:
            index = keys
    tensors = {name: torch.stack(values) for name, values in result.items()}
    tensors["index_k"] = index
    if not all(t.isfinite().all() for t in tensors.values()):
        raise ValueError("nonfinite component reference")
    registry.make_golden_dir(path.parent)
    registry.publish(lambda tmp: torch.save(tensors, tmp), path)
    print(datetime.now(timezone.utc), "complete", path, flush=True)


if __name__ == "__main__":
    main()
