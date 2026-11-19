# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-preview prefill, in process, through the adapter: the call sequence a co-located decode uses.

    adapter.build_runtime -> adapter.allocate_kv_cache -> runtime.compile -> runtime.prefill_chunk per 4096-token chunk

on an already open 8x4 mesh (torus-XY fabric, dev layout ``glm_prefill_sp8_tp4``), with a golden prompt
(``reference/hy4/generate_golden.py`` trace, ``PREFILL_TRACE_DIR``). The weight cache is built from the checkpoint by
the runtime where it is missing. Then, per layer, against the golden:

  * the residual streams after the layer (``on_layer_hidden`` tap; golden streams from ``HY4_PF_STREAMS_DIR``,
    ``layer_{L}.pt`` ``[S, 4, H]``), per stream;
  * the KVPE cache (latent / k_pe halves) and the index-key cache (rope / nope halves), read back with
    ``tt/hy4/kv_cache.read_chip_slabs`` and de-striped with ``KvStripe``.

Also records build / compile / per-chunk wall time and DRAM per chip after the weights and after the caches.

Env: ``HY4_PF_LAYERS`` (6), ``HY4_PF_FIRST_LAYER`` (0; > 0 only builds weights, see ``HY4_PF_BUILD_ONLY``),
``HY4_PF_TOKENS`` (4096), ``HY4_PF_MAX_SEQ`` (tokens rounded up to 8192), ``HY4_PF_USERS`` (2), ``HY4_PF_SLOT`` (1),
``HY4_PF_KV_ONLY_LAST`` (0), ``HY4_PF_RESIDUAL`` (1: tap and score the residual), ``HY4_PF_BUILD_ONLY`` (0: 1 builds the
runtime, i.e. the weight cache, and stops), ``HY4_PF_REPORT`` (JSON path), ``HY4_PF_FLOOR`` (0 = record only),
``HY4_PF_DUMP_DIR`` (optional: save the host read-back of both caches of the prompt slot), ``HY4_PF_PERF_PASSES``
(0: extra timed passes of the prompt into another slot, no tap), ``HY4_PF_TAP_LAYERS`` ("all" or "0,5,77"),
``HY4_PF_KV_FORMAT`` (``scaled_fp8``, the runner's default, or ``bf16_rm``: plain bf16 ROW_MAJOR 576-wide rows),
``HY4_PF_EXPERT_DTYPE`` (unset = the runner's BFP4 routed experts; ``bfp8`` builds and runs BFP8 ones, A/B only).
With all 78 layers and the tap on, the last layer's streams at the last position are read out on the host
(``hc_head`` -> final norm -> ``lm_head``) and scored against the golden's next-token logits.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.hy4.golden import load_rows, pcc
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.hy4 import layout as hy4_layout

CHUNK = 4096
MESH = (8, 4)
L1_SMALL = 1536  # GLM53Adapter.l1_small_size
KV_LORA, ROPE, INDEX_DIM = 512, 64, 128

LAYERS = int(os.environ.get("HY4_PF_LAYERS", "6"))
FIRST = int(os.environ.get("HY4_PF_FIRST_LAYER", "0"))
TOKENS = int(os.environ.get("HY4_PF_TOKENS", "4096"))
MAX_SEQ = int(os.environ.get("HY4_PF_MAX_SEQ", str(max(8192, -(-TOKENS // 8192) * 8192))))
USERS = int(os.environ.get("HY4_PF_USERS", "2"))
SLOT = int(os.environ.get("HY4_PF_SLOT", "1"))
KV_ONLY_LAST = os.environ.get("HY4_PF_KV_ONLY_LAST", "0") == "1"
RESIDUAL = os.environ.get("HY4_PF_RESIDUAL", "1") == "1"
BUILD_ONLY = os.environ.get("HY4_PF_BUILD_ONLY", "0") == "1"
PERF_PASSES = int(os.environ.get("HY4_PF_PERF_PASSES", "0"))
TAP_LAYERS = os.environ.get("HY4_PF_TAP_LAYERS", "all")
FLOOR = float(os.environ.get("HY4_PF_FLOOR", "0"))
TRACE = Path(os.environ.get("PREFILL_TRACE_DIR", "/nonexistent"))
STREAMS = Path(os.environ["HY4_PF_STREAMS_DIR"]) if os.environ.get("HY4_PF_STREAMS_DIR") else None


def _dram(mesh_device) -> dict:
    v = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return {
        "total_gb": v.total_bytes_per_bank * v.num_banks / 1e9,
        "allocated_gb": v.total_bytes_allocated_per_bank * v.num_banks / 1e9,
        "free_gb": v.total_bytes_free_per_bank * v.num_banks / 1e9,
    }


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            MESH,
            torus_xy_device_params(fabric_payload_size=moe_fabric_payload(GLM53Config), l1_small_size=L1_SMALL),
            id="torus-xy-8x4",
        )
    ],
    indirect=True,
)
@pytest.mark.timeout(0)
def test_hy4_prefill_inprocess(mesh_device, device_params, monkeypatch):
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

    if not BUILD_ONLY and not (TRACE / "metadata.json").is_file():
        pytest.skip(f"no golden trace at {TRACE} (PREFILL_TRACE_DIR)")
    monkeypatch.setenv(hy4_layout.LAYOUT_ENV, os.environ.get(hy4_layout.LAYOUT_ENV) or hy4_layout.DEV_LAYOUT)
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", str(MAX_SEQ))
    report: dict = {"layers": LAYERS, "first_layer": FIRST, "tokens": TOKENS, "max_seq": MAX_SEQ, "users": USERS}
    report["env"] = {k: v for k, v in os.environ.items() if k.startswith(("PREFILL_", "HY4_"))}
    report["dram_open"] = _dram(mesh_device)

    adapter = get_adapter("hy4_preview")
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = MAX_SEQ
    single = FIRST == 0
    params = PrefillRunParams(
        mesh_shape=MESH,
        num_layers=LAYERS,
        first_layer_idx=FIRST,
        is_first_rank=single,
        is_last_rank=True,
        max_seq_len=MAX_SEQ,
        chunk_size=CHUNK,
        num_users=USERS,
        capacity_factor=int(os.environ.get("PREFILL_CAPACITY_FACTOR", 8)),
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=KV_ONLY_LAST,
        weight_cache_path=adapter.weight_cache_path(MESH, sp_axis=0),
        tp_shard_kv=adapter.tp_shard_kv_default,
        sp_axis=0,
        tp_axis=1,
        sparse_kv_cache_format=MlaKvCacheFormat(os.environ.get("HY4_PF_KV_FORMAT", "scaled_fp8")),
    )
    logger.info(f"[hy4-pf] weight cache: {params.weight_cache_path}")

    expert_dtype = os.environ.get("HY4_PF_EXPERT_DTYPE")  # bring-up A/B: "bfp8" builds BFP8 routed experts
    if expert_dtype:
        from models.demos.deepseek_v3_d_p.tt.hy4.runtime import TtHy4Runtime

        dtype = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[expert_dtype]

        class _ExpertDtypeRuntime(TtHy4Runtime):
            def __init__(self, mesh_device, hf_config, state_dict, config):
                config.routed_expert_weights_dtype = dtype  # the adapter has no knob for it
                super().__init__(mesh_device=mesh_device, hf_config=hf_config, state_dict=state_dict, config=config)

        monkeypatch.setattr(adapter, "_runtime_cls", lambda: _ExpertDtypeRuntime)
    t0 = time.perf_counter()
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    report["build_runtime_s"] = time.perf_counter() - t0
    kv_caches = None
    try:
        kv_caches = _run(runtime, adapter, mesh_device, hf_config, params, report)
    finally:
        _teardown(runtime, mesh_device)
    # What a co-located decode gets back when it drops the prefill model and keeps the caches: every weight is
    # owned by the model's modules, so releasing the runtime frees them.
    runtime.model = None
    del runtime
    gc.collect()
    ttnn.synchronize_device(mesh_device)
    report["dram_after_model_free"] = _dram(mesh_device)
    if kv_caches is not None:
        ttnn.deallocate(kv_caches.kvpe.storage)
        if kv_caches.index is not None:
            ttnn.deallocate(kv_caches.index)
        report["dram_after_cache_free"] = _dram(mesh_device)
    logger.info(
        f"[hy4-pf] DRAM per chip after freeing the model: {report['dram_after_model_free']}; "
        f"after the caches: {report.get('dram_after_cache_free')}"
    )
    _write(report)


def _teardown(runtime, mesh_device) -> None:
    """What must happen before the mesh closes: the MoE / sparse-MLA sub-device managers and TT_CCL's persistent
    buffers and semaphores go first (left registered they have segfaulted the close, TtPrefillRuntime.release_trace)."""
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import clear_tt_ccl_cache

    for step in (runtime.release_trace, clear_tt_ccl_cache):
        try:
            step()
        except Exception as e:  # keep tearing down: a half-released model must not abort the mesh close
            logger.warning(f"[hy4-pf] teardown step {step.__name__} failed: {e}")
    ttnn.synchronize_device(mesh_device)


def _run(runtime, adapter, mesh_device, hf_config, params, report):
    from models.demos.deepseek_v3_d_p.tt.hy4.ihc import streams_to_host
    from models.demos.deepseek_v3_d_p.tt.hy4.kv_cache import read_chip_slabs
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import normalized_hadamard_matrix
    from models.demos.deepseek_v3_d_p.tt.runners.hy4_checkpoint import half_split_to_interleaved_perm

    single = FIRST == 0
    report["dram_after_weights"] = _dram(mesh_device)
    logger.info(f"[hy4-pf] build_runtime {report['build_runtime_s']:.1f}s; DRAM {report['dram_after_weights']}")
    if BUILD_ONLY or not single:
        _write(report)
        return None

    kv_caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    report["dram_after_caches"] = _dram(mesh_device)
    report["kv_layout"] = runtime.kv_layout(kv_caches)
    t0 = time.perf_counter()
    runtime.compile(kv_caches)
    report["compile_s"] = time.perf_counter() - t0
    report["dram_after_compile"] = _dram(mesh_device)

    meta = json.loads((TRACE / "metadata.json").read_text())
    ids = [int(t) for t in meta["token_ids"][:TOKENS]]
    assert len(ids) == TOKENS, f"golden has {len(meta['token_ids'])} tokens < {TOKENS}"
    stripe = runtime.kv_stripe

    # --- residual tap: the block output of every layer that produces one, per chunk ---
    resid: dict[int, list] = {}
    if RESIDUAL:
        n = int(hf_config.hc_mult)

        wanted = None if TAP_LAYERS == "all" else {int(v) for v in TAP_LAYERS.split(",") if v}

        def tap(layer_idx, x):
            if wanted is not None and layer_idx not in wanted:
                return
            ttnn.synchronize_device(mesh_device)
            width = x.shape[-1] * MESH[1]
            if width == n * hf_config.hidden_size:
                host = streams_to_host(x, mesh_device, n, 0, 1)
            else:  # plain residual (PREFILL_HY4_IHC=0): [T, 1, H]
                host = streams_to_host(x, mesh_device, 1, 0, 1)
            resid.setdefault(layer_idx, []).append(host.to(torch.bfloat16))

        runtime._on_layer_hidden = tap

    # --- prefill ---
    chunk_s = []
    for start in range(0, TOKENS, CHUNK):
        end = min(start + CHUNK, TOKENS)
        chunk_ids = ids[start:end] + [0] * (CHUNK - (end - start))
        tt_in = runtime.make_chunk_input(chunk_ids)
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        runtime.prefill_chunk(tt_in, kv_caches, slot_id=SLOT, actual_start=start, actual_end=end)
        ttnn.synchronize_device(mesh_device)
        chunk_s.append(time.perf_counter() - t0)
        logger.info(f"[hy4-pf] chunk [{start}, {end}) {chunk_s[-1]:.2f}s")
    runtime._on_layer_hidden = None
    report["chunk_s"] = chunk_s
    report["tokens_per_s_incl_tap"] = TOKENS / sum(chunk_s)
    report["dram_after_prefill"] = _dram(mesh_device)

    # --- timing: the same prompt again into another user slot, no tap, one device sync per chunk ---
    if PERF_PASSES:
        other = (SLOT + 1) % USERS
        assert other != SLOT, "HY4_PF_PERF_PASSES needs HY4_PF_USERS >= 2 (the timed passes go to another slot)"
        passes = []
        for _ in range(PERF_PASSES):
            times = []
            for start in range(0, TOKENS, CHUNK):
                end = min(start + CHUNK, TOKENS)
                tt_in = runtime.make_chunk_input(ids[start:end] + [0] * (CHUNK - (end - start)))
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                runtime.prefill_chunk(tt_in, kv_caches, slot_id=other, actual_start=start, actual_end=end)
                ttnn.synchronize_device(mesh_device)
                times.append(time.perf_counter() - t0)
            passes.append(times)
            logger.info(
                f"[hy4-pf] timed pass: chunks {[round(t, 3) for t in times]} s, {TOKENS / sum(times):.1f} tokens/s"
            )
        report["perf_chunk_s"] = passes
        report["perf_tokens_per_s"] = [TOKENS / sum(t) for t in passes]

    # --- last position: what HF makes of the last layer's streams (hc_head -> final norm -> lm_head), on the host ---
    last = LAYERS - 1
    if (
        last in resid
        and LAYERS == len(hf_config.indexer_types)
        and (TRACE / "final" / "logits_last.safetensors").is_file()
    ):
        from safetensors.torch import load_file

        from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint
        from models.demos.deepseek_v3_d_p.reference.hy4.model import hyper_head, rms_norm

        ckpt = Hy4Checkpoint(adapter._checkpoint_dir())
        x4 = torch.cat(resid[last])[TOKENS - 1 : TOKENS].float()  # [1, 4, H]
        h = hyper_head(
            x4,
            ckpt.get("model.hc_head.hc_head_fn", torch.float32),
            ckpt.get("model.hc_head.hc_head_base", torch.float32),
            ckpt.get("model.hc_head.hc_head_scale", torch.float32),
            ckpt.config,
        )
        h = rms_norm(h, ckpt.get("model.norm.weight", torch.float32), ckpt.config.rms_norm_eps)
        logits = (h @ ckpt.get("lm_head.weight", torch.float32).T)[0]
        gold = load_file(str(TRACE / "final" / "logits_last.safetensors"))["logits_last"].float()
        report["last_position"] = {
            "logits_pcc": pcc(logits, gold),
            "argmax_device": int(logits.argmax()),
            "argmax_golden": int(gold.argmax()),
            "golden_top5": gold.topk(5).indices.tolist(),
            "device_top5": logits.topk(5).indices.tolist(),
        }
        logger.info(
            f"[hy4-pf] last position (host hc_head + norm + lm_head on the device streams): {report['last_position']}"
        )

    # --- caches back to host, once ---
    num_cache_layers = LAYERS
    t0 = time.perf_counter()
    kv_slabs = read_chip_slabs(kv_caches.kvpe.storage, mesh_device, stripe)  # [chips, slots, rows, 656]
    ik_slabs = read_chip_slabs(kv_caches.index, mesh_device, stripe).float()  # [chips, slots, rows, 128]
    report["readback_s"] = time.perf_counter() - t0
    full_layers = report["kv_layout"]["full_indexer_layers"]
    n_full = len([layer for layer in full_layers if layer < LAYERS])
    hadamard = normalized_hadamard_matrix(INDEX_DIM).float()
    perm = half_split_to_interleaved_perm(ROPE)
    dump = os.environ.get("HY4_PF_DUMP_DIR")
    if dump:
        Path(dump).mkdir(parents=True, exist_ok=True)

    rows = []
    for layer in range(LAYERS):
        row = {"layer": layer, "indexer": hf_config.indexer_types[layer]}
        phys = stripe.destripe(kv_slabs[:, SLOT * num_cache_layers + layer], TOKENS)
        got = kv_caches.kvpe.unpack_host(phys).float()
        gold = load_rows(TRACE, f"kv_cache/layer_{layer}", f"kv_post_transform_layer_{layer}", 0, TOKENS).float()
        row["kvpe_nope"] = pcc(got[:, :KV_LORA], gold[:, :KV_LORA])
        row["kvpe_pe"] = pcc(got[:, KV_LORA:], gold[:, KV_LORA:][:, perm])
        if dump:
            torch.save(phys.clone(), Path(dump) / f"kvpe_packed_layer_{layer}.pt")
        if layer in full_layers:
            rank = full_layers.index(layer)
            got_ik = stripe.destripe(ik_slabs[:, SLOT * n_full + rank], TOKENS) @ hadamard
            gold_ik = load_rows(TRACE, f"dsa/indexer_k_layer_{layer}", f"indexer_k_layer_{layer}", 0, TOKENS).float()
            row["index_k_rope"] = pcc(got_ik[:, : INDEX_DIM // 2], gold_ik[:, : INDEX_DIM // 2])
            row["index_k_nope"] = pcc(got_ik[:, INDEX_DIM // 2 :], gold_ik[:, INDEX_DIM // 2 :])
        if layer in resid and STREAMS is not None and (STREAMS / f"layer_{layer}.pt").is_file():
            dev = torch.cat(resid[layer])[:TOKENS].float()  # [T, n or 1, H]
            ref = torch.load(STREAMS / f"layer_{layer}.pt", weights_only=True)[:TOKENS].float()  # [T, 4, H]
            if dev.shape[1] == ref.shape[1]:
                row["streams"] = pcc(dev, ref)
                row["streams_min"] = min(pcc(dev[:, i], ref[:, i]) for i in range(ref.shape[1]))
            else:  # no iHC on device: compare the one residual with every golden stream
                row["resid_vs_stream_best"] = max(pcc(dev[:, 0], ref[:, i]) for i in range(ref.shape[1]))
        rows.append(row)
        logger.info(
            "[hy4-pf] " + " ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
        )
    # rows past the prompt in the prompt's slot (first cache layer): zero, or whatever was there before
    tail = kv_caches.kvpe.unpack_host(stripe.destripe(kv_slabs[:, SLOT * num_cache_layers]))[TOKENS:].float()
    report["tail_rows_nonzero"] = int(torch.count_nonzero(tail.abs().sum(-1)))
    grid_end = -(-TOKENS // 32) * 32 - TOKENS  # rows [TOKENS, ceil32(TOKENS)): written with the chunk's pad tokens
    report["tail_rows_nonzero_past_write_grid"] = int(torch.count_nonzero(tail[grid_end:].abs().sum(-1)))
    report["rows"] = rows
    _write(report)

    for row in rows:
        for key, v in row.items():
            if key.startswith(("kvpe", "index_k", "streams")):
                # explicit label for the device runner's "lowest pcc per label" summary
                logger.info(f"L{row['layer']:02d} {key}: pcc={v:.6f}")
    if FLOOR:
        bad = [
            (r["layer"], k, v)
            for r in rows
            for k, v in r.items()
            if isinstance(v, float) and k != "layer" and v < FLOOR
        ]
        assert not bad, f"below {FLOOR}: {bad}"
    return kv_caches


def _write(report: dict) -> None:
    out = os.environ.get("HY4_PF_REPORT")
    if out:
        Path(out).write_text(json.dumps(report, indent=1, default=str))
