# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Mistral Large 4's serving golden (the adapter's ``prefill_trace_default``) against a 4x4 stage's KV cache.

The KV PCC gate of a serving run (the producer's ``_read_slot_kv_and_check_pcc_mla``, run_multirank_pcc.sh) scores each
layer's KVPE slot against the golden's ``kv_cache`` stream of ``golden_kvpe_layer(layer)`` with ``cache_half_pccs``,
the pe half re-based from the trace's half-split rope to the cache's interleaved one. This test scores a stage's slots
the same way, in the serving cache format (scaled FP8, TP-deduped), read back with ``kvpe_cache_to_host``:

* L0-3: the first stage's layers fed the golden's ``token_ids`` (the producer's prompt pool); 3 is a NoPE layer.
* L35-39: [35, 40) fed the trace's layer-35 input (teacher-fed, the stage before it is not run); 35 is the NoPE KV
  source and 39 its consumer, whose slot holds 35's record and is scored against 35's golden.

Each stage runs a second user slot with a known fault, which must land below the bar:

* L0-3: the pool the producer built from the raw vLLM trace before this golden existed (its 60 prompt ids repeated),
  so the rows past the prompt hold KV of other tokens than the golden's.
* L35-39: the layer-34 input instead of layer 35's (an activation handed to the wrong layer).

Two scoring controls need no device: the pe half scored with the other rope pairing (must fall below the bar on rope
layers, which pins the trace's half-split order), and the consumer scored against a layer that is not its source.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.runners.runner_utils import load_trace_token_ids
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.test_prefill_chunk_traced_vs_eager import (
    ML4_CHUNK,
    ML4_MAX_SEQ_LEN,
    ML4_NUM_LINKS,
    _build,
    _ml4_device_params,
)
from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import (
    _load_golden_kv_post,
    golden_kvpe_layer,
    kvpe_cache_to_host,
)
from models.demos.deepseek_v3_d_p.utils.test_utils import cache_half_pccs

ADAPTER = get_adapter("mistral_large_4")
GOLDEN_DIR = os.environ.get("PREFILL_TRACE_DIR") or ADAPTER.prefill_trace_default
CHUNKS = 3  # 7680 of the golden's 8192 rows, whole 2560-token chunks
ROWS = CHUNKS * ML4_CHUNK
KV_LORA = MistralLarge4Config.KV_LORA_RANK
SLOT_CLEAN, SLOT_FAULT = 0, 1
STAGES = {"L0-3": (0, 4), "L35-39": (35, 5)}
NOPE_LAYERS = {3, 35, 39}
# Proposed per-layer KV bar (min of the latent and pe PCC, scaled-FP8 cache, 7680 rows), set from one run at
# d57e2f176b7 on a 4x4 tray half (tt_metal_tracker-5nmd.4.4); the owner sets the final bar:
# * clean: L0-3 0.99938-0.99966 latent, pe >= 0.99995; L35-39 0.99778 (38) - 0.99960 latent, pe >= 0.99992 (the stage's
#   own layers 36-38 compound the device error over the teacher-fed input of 35)
# * faults, every layer: stale prompt pool 0.17-0.83; layer-34 input 0.90-0.95; consumer 39 against layer 38's golden
#   0.008; the other rope pairing on a rope layer -0.002-0.064
# 0.99 sits 0.0078 under the worst clean layer and 0.044 over the best fault.
KV_BAR = 0.99


def _score(golden_dir, natural, num_layers: int, first: int, slot: int) -> dict:
    """Per stage layer (global index): the (latent, pe) PCCs of ``slot``'s KV against the golden, and the pe max abs."""
    out = {}
    for i in range(num_layers):
        layer = first + i
        dev = natural(slot * num_layers + i)[:ROWS]
        golden = _load_golden_kv_post(golden_dir, golden_kvpe_layer(MistralLarge4Config, layer), ROWS)
        latent, pe = cache_half_pccs(golden, dev, KV_LORA, pe_interleave=True)
        _, pe_flipped = cache_half_pccs(golden, dev, KV_LORA, pe_interleave=False)
        out[layer] = {
            "latent": float(latent),
            "pe": float(pe),
            "pe_flipped": float(pe_flipped),
            "pe_max_abs": float(dev[:, KV_LORA:].abs().max()),
            "dev": dev,
        }
    return out


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 4),
            _ml4_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4-sp0",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("stage", list(STAGES), ids=list(STAGES))
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(900)
def test_ml4_stage_kv_vs_serving_golden(mesh_device, device_params, stage):
    from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_dense_lm_head import MOCK, _trace
    from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_trace import _cache_path, _to_mesh
    from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as W
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import STAGE_SP_AXIS

    if MOCK:
        pytest.skip("device test")
    if not os.path.isfile(os.path.join(GOLDEN_DIR, "metadata.json")):
        pytest.skip(f"no serving golden at {GOLDEN_DIR}")
    first, n = STAGES[stage]
    hf_config = mistral_large_4_hf_config(max_seq=ML4_MAX_SEQ_LEN)
    cache = _cache_path()
    for layer in range(first, first + n):
        if not W.layer_cache_complete(cache, layer, mesh_device, hf_config):
            pytest.skip(f"layer {layer} is not in the weight cache {cache}")

    rows = [slice(c * ML4_CHUNK, (c + 1) * ML4_CHUNK) for c in range(CHUNKS)]
    if first == 0:
        pool = load_trace_token_ids(GOLDEN_DIR)
        assert len(pool) >= ROWS
        prompt = load_trace_token_ids(ADAPTER.test_prefill_trace_default)  # the raw trace: the 60 prompt ids
        stale = (prompt * -(-ROWS // len(prompt)))[:ROWS]  # the producer's _load_token_pool over the raw trace
        inputs = {
            SLOT_CLEAN: [lambda rt, r=r: rt.make_chunk_input(pool[r]) for r in rows],
            SLOT_FAULT: [lambda rt, r=r: rt.make_chunk_input(stale[r]) for r in rows],
        }
    else:
        trace = _trace()
        hidden = trace.get_decoder_input(first, rows=slice(0, ROWS)).float()
        wrong = trace.get_decoder_input(first - 1, rows=slice(0, ROWS)).float()
        inputs = {
            SLOT_CLEAN: [lambda rt, r=r: _to_mesh(mesh_device, hidden[r]) for r in rows],
            SLOT_FAULT: [lambda rt, r=r: _to_mesh(mesh_device, wrong[r]) for r in rows],
        }

    runtime, caches = _build(
        mesh_device,
        hf_config,
        cache,
        n,
        ML4_NUM_LINKS,
        False,
        model="mistral_large_4",
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=False,
        max_seq_len=ML4_MAX_SEQ_LEN,
        chunk_size=ML4_CHUNK,
        num_users=2,
        kv_only_last_layer=False,
        sp_axis=STAGE_SP_AXIS,
        tp_axis=1 - STAGE_SP_AXIS,
        tp_shard_kv=True,
    )
    try:
        assert runtime.inbound_tails == [], runtime.inbound_tails  # both stages start on a full-indexer KV-owning layer
        for slot, makers in inputs.items():
            for c, make in enumerate(makers):
                out = runtime.prefill_chunk(
                    make(runtime),
                    caches,
                    slot_id=slot,
                    actual_start=c * ML4_CHUNK,
                    actual_end=(c + 1) * ML4_CHUNK,
                    request_id=c,
                )
                ttnn.deallocate(out)
        ttnn.synchronize_device(mesh_device)
        natural = kvpe_cache_to_host(caches.kvpe, mesh_device, runtime.config)
        clean = _score(GOLDEN_DIR, natural, n, first, SLOT_CLEAN)
        fault = _score(GOLDEN_DIR, natural, n, first, SLOT_FAULT)
    finally:
        ttnn.deallocate(caches.kvpe.storage)
        if caches.index is not None:
            ttnn.deallocate(caches.index)

    failures = []
    for layer, s in clean.items():
        f = fault[layer]
        logger.info(
            f"[ml4 serving golden {stage}] layer {layer} (golden {golden_kvpe_layer(MistralLarge4Config, layer)}): "
            f"latent {s['latent']:.6f} pe {s['pe']:.6f} (other rope pairing {s['pe_flipped']:.6f}, pe max abs "
            f"{s['pe_max_abs']:.3g}); fault latent {f['latent']:.6f} pe {f['pe']:.6f}"
        )
        if min(s["latent"], s["pe"]) < KV_BAR:
            failures.append(f"layer {layer}: clean KV PCC latent {s['latent']:.6f} pe {s['pe']:.6f} < {KV_BAR}")
        if layer in NOPE_LAYERS:
            if s["pe_max_abs"] != 0:
                failures.append(f"NoPE layer {layer}: device k_pe is not zero (max abs {s['pe_max_abs']})")
        elif s["pe_flipped"] >= KV_BAR:
            failures.append(
                f"layer {layer}: the other rope pairing scores {s['pe_flipped']:.6f}, the order is unpinned"
            )
        if min(f["latent"], f["pe"]) >= KV_BAR:
            failures.append(f"layer {layer}: the fault slot's KV PCC {min(f['latent'], f['pe']):.6f} passes the bar")
    fault_min = min(min(f["latent"], f["pe"]) for f in fault.values())
    logger.info(
        f"[ml4 serving golden {stage}] clean min {min(min(s['latent'], s['pe']) for s in clean.values()):.6f}, fault min {fault_min:.6f}"
    )

    if first <= 35 < 39 < first + n:
        # The consumer scored against a layer that is not its source (38) must fail: the mapping is what passes it.
        wrong = _load_golden_kv_post(GOLDEN_DIR, 38, ROWS)
        latent, _ = cache_half_pccs(wrong, clean[39]["dev"], KV_LORA, pe_interleave=True)
        logger.info(f"[ml4 serving golden {stage}] consumer 39 against layer 38's golden: latent {latent:.6f}")
        if latent >= KV_BAR:
            failures.append(f"consumer 39 scored against layer 38's golden passes ({latent:.6f})")
        if not torch.equal(clean[39]["dev"], clean[35]["dev"]):
            failures.append("consumer 39's KV slot differs from its source 35's")
    assert not failures, f"{len(failures)} failure(s):\n" + "\n".join(failures)
