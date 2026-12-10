# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scratch probe: the window-only cache at 1,049,600 on device, one user count per process.

``test_window_users[n]`` allocates n users with the adapter's window-only cache (global layers at full depth, local
layers in two-chunk circular slabs plus their decode-format rings), warms up as the runner does, prefills the first
three chunks of the TTFT document into slot n-1 and resumes mid-chunk inside them, as a multi-turn follow-up does;
above DOC_USERS the warm-up must stop with an out-of-memory error, not hang.
``test_window_document_1m`` allocates 7 users and prefills ERGO_DOC_1M into slot 6 end to end (rings exported after
every chunk), then logs the next-token top-5 and a 32-token continuation, to compare with the full-depth run.
``test_window_throughput`` times 100K tokens through the serving runtime on the full-depth and the window-only cache,
alternated, then the ring export, import and compare alone over 20 loops each; ``swaps-on`` runs the runtime with
online expert swaps between chunks and logs each pass's swaps and host time next to its throughput, and
``replicas-on`` adds a spare expert slot per chip and MoE layer for hot-expert replicas. Each mode logs the DRAM
allocator's view after compile, so modes compare the spare slots' cost.
"""

import json
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.ergo_d_p.tests.common import CHUNK_SIZE, DEVICE_PARAMS, MESH_SHAPE, TTFT_DOC
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import (
    DOC,
    RESULTS,
    _chunk,
    _document,
    _dram,
    _logit_row,
    _runtime,
)
from models.demos.ergo_d_p.tests.test_ergo_users_probe import _params

DEPTH = 1_049_600
DOC_USERS = 7
WARM_CHUNKS = 3
RESUME_AT = 13_664
THROUGHPUT_TOKENS = 100_000
THROUGHPUT_PASSES = 2
EXPORT_LOOPS = 20
OTHER_DOC_TOKENS = 4 * CHUNK_SIZE
EXACT_POSITIONS = 16


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("users", [4, 5, 6, 7, 8], ids=lambda n: f"n{n}")
@pytest.mark.timeout(3600)
def test_window_users(mesh_device, device_params, users, expect_error):
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, DEPTH, users)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    row = {"users": users, "depth": DEPTH, "after_runtime": _dram(mesh_device)}
    logger.info(f"[ergo-window] n={users}: runtime built at {DEPTH}: {row['after_runtime']}")
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    row["after_kv"] = _dram(mesh_device)
    logger.info(f"[ergo-window] n={users}: allocated, {row['after_kv']}")
    if users > DOC_USERS:
        with expect_error(RuntimeError, "Out of Memory"):
            runtime.compile(kv)
        row["result"] = "OOM at warm-up"
        logger.info(f"[ergo-window] n={users}: out of memory at warm-up, as sized")
        (RESULTS / f"window-n{users}.json").write_text(json.dumps(row, indent=1))
        return
    t = time.perf_counter()
    runtime.compile(kv)
    ttnn.synchronize_device(mesh_device)
    row["warmup_s"] = round(time.perf_counter() - t, 1)
    logger.info(f"[ergo-window] n={users}: warm-up done in {row['warmup_s']} s")
    ids = json.loads(TTFT_DOC.read_text())["ids"]
    end = WARM_CHUNKS * CHUNK_SIZE
    plan = [(a, a + CHUNK_SIZE) for a in range(0, end, CHUNK_SIZE)] + [(RESUME_AT, RESUME_AT + CHUNK_SIZE)]
    row["chunk_s"] = []
    for start, stop in plan:
        t = time.perf_counter()
        logits = _chunk(runtime, ids[start:stop], start, stop, users - 1, kv, skip_lm_head=start != RESUME_AT)
        ttnn.synchronize_device(mesh_device)
        row["chunk_s"].append(round(time.perf_counter() - t, 3))
        if logits is not None:
            logits.deallocate(True)
    row["after_chunks"] = _dram(mesh_device)
    logger.info(
        f"[ergo-window] n={users}: PASS {len(plan)} chunks on slot {users - 1} (resume at {RESUME_AT}) in "
        f"{row['chunk_s']} s, {row['after_chunks']}"
    )
    (RESULTS / f"window-n{users}.json").write_text(json.dumps(row, indent=1))


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(5400)
def test_window_document_1m(mesh_device, device_params):
    assert DOC, "ERGO_DOC_1M names the prompt"
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, DEPTH, DOC_USERS)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    logger.info(f"[ergo-window] {DOC_USERS} users at {DEPTH}: {_dram(mesh_device)}")
    runtime.compile(kv)
    _document(mesh_device, runtime, kv, DOC_USERS - 1, DEPTH)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "expert_swaps, expert_replicas",
    [(False, False), (True, False), (True, True)],
    ids=["swaps-off", "swaps-on", "replicas-on"],
)
@pytest.mark.timeout(3600)
def test_window_throughput(mesh_device, device_params, expert_swaps, expert_replicas):
    """100K tokens of the TTFT document, full-depth vs window-only cache; each pass follows another document."""
    from models.demos.ergo_d_p.tt.kv_migration import export_window_rings, import_window_rings, rings_hold_slabs
    from models.demos.gpt_oss_d_p.tt.attention import allocate_kv_cache

    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, DEPTH, 1)
    hf_config, runtime = _runtime(
        mesh_device, adapter, params, online_expert_swaps=expert_swaps, expert_replicas=expert_replicas
    )
    swaps = runtime.expert_swaps
    window_kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    full_kv = allocate_kv_cache(
        mesh_device,
        num_layers=params.num_layers,
        max_seq_len=DEPTH,
        sp_axis=params.sp_axis,
        num_users=1,
        head_dim=hf_config.head_dim,
        bank_aligned=True,
    )
    caches = {"full": full_kv, "window": window_kv}
    for kv in caches.values():
        runtime.compile(kv)
    ids = json.loads(TTFT_DOC.read_text())["ids"][:THROUGHPUT_TOKENS]
    assert DOC, "ERGO_DOC_1M names the document prefilled before each timed pass"
    other = json.loads(Path(DOC).read_text())["ids"][:OTHER_DOC_TOKENS]
    row = {"tokens": len(ids), "after_compile": _dram(mesh_device), "passes": {name: [] for name in caches}}
    logger.info(f"[ergo-window] DRAM after compile, expert replicas {expert_replicas}: {row['after_compile']}")
    if swaps is not None:
        row["expert_swaps"] = {name: [] for name in caches}
    for _ in range(THROUGHPUT_PASSES):
        for name, kv in caches.items():
            for start in range(0, len(other), CHUNK_SIZE):
                _chunk(runtime, other[start : start + CHUNK_SIZE], start, start + CHUNK_SIZE, 0, kv)
            ttnn.synchronize_device(mesh_device)
            first = len(swaps.boundaries) if swaps is not None else 0
            t = time.perf_counter()
            for start in range(0, len(ids), CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, len(ids))
                _chunk(runtime, ids[start:stop], start, stop, 0, kv)
            ttnn.synchronize_device(mesh_device)
            row["passes"][name].append(round(len(ids) / (time.perf_counter() - t), 1))
            swapped = ""
            if swaps is not None:
                row["expert_swaps"][name].append(swaps.totals(first))
                swapped = f", expert swaps {row['expert_swaps'][name][-1]}"
            logger.info(f"[ergo-window] throughput {name}: {row['passes'][name][-1]} tok/s{swapped}")
    t = time.perf_counter()
    for _ in range(EXPORT_LOOPS):
        export_window_rings(
            mesh_device, window_kv[0], window_kv.rings, runtime.model.ccl, slot=0, end=len(ids), chunk_size=CHUNK_SIZE
        )
    ttnn.synchronize_device(mesh_device)
    row["export_ms"] = round((time.perf_counter() - t) / EXPORT_LOOPS * 1e3, 2)
    t = time.perf_counter()
    for _ in range(EXPORT_LOOPS):
        import_window_rings(
            mesh_device, window_kv[0], window_kv.rings, runtime.model.ccl, slot=0, end=len(ids), chunk_size=CHUNK_SIZE
        )
    ttnn.synchronize_device(mesh_device)
    row["import_ms"] = round((time.perf_counter() - t) / EXPORT_LOOPS * 1e3, 2)
    t = time.perf_counter()
    for _ in range(EXPORT_LOOPS):
        rings_hold_slabs(
            mesh_device, window_kv[0], window_kv.rings, runtime.model.ccl, slot=0, end=len(ids), chunk_size=CHUNK_SIZE
        )
    row["check_ms"] = round((time.perf_counter() - t) / EXPORT_LOOPS * 1e3, 2)
    best = {name: max(passes) for name, passes in row["passes"].items()}
    row["window_vs_full"] = round(best["window"] / best["full"] - 1, 4)
    swapped = f"; expert swaps in all passes {swaps.totals()}" if swaps is not None else ""
    logger.info(
        f"[ergo-window] throughput best of {THROUGHPUT_PASSES}: full {best['full']} tok/s, window {best['window']} "
        f"tok/s ({row['window_vs_full']:+.2%}); ring export {row['export_ms']} ms, import {row['import_ms']} ms, check {row['check_ms']} ms per chunk ({EXPORT_LOOPS} loops){swapped}"
    )
    mode = "-replicas" if expert_replicas else "-swaps" if expert_swaps else ""
    (RESULTS / f"window-throughput{mode}.json").write_text(json.dumps(row, indent=1))


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(3600)
def test_window_replicas_exact(mesh_device, device_params):
    """100K logits with planned swaps and replicas equal those of fixed identity and final placements, bit for bit."""
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, DEPTH, 1)
    hf_config, runtime = _runtime(mesh_device, adapter, params, online_expert_swaps=True, expert_replicas=True)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    runtime.compile(kv)
    ids = json.loads(TTFT_DOC.read_text())["ids"][:THROUGHPUT_TOKENS]
    last = (len(ids) - 1) // CHUNK_SIZE * CHUNK_SIZE
    positions = torch.linspace(last, len(ids) - 1, EXACT_POSITIONS).long().tolist()
    planner = runtime.expert_swaps

    def last_chunk_logits(swaps) -> torch.Tensor:
        """Prefill the document with ``swaps`` driving the boundaries; logits at ``positions``."""
        runtime.expert_swaps = swaps
        for start in range(0, len(ids), CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, len(ids))
            out = _chunk(runtime, ids[start:stop], start, stop, 0, kv, skip_lm_head=start != last)
        rows = torch.stack([_logit_row(mesh_device, out, last, p, hf_config.vocab_size) for p in positions])
        out.deallocate(True)
        return rows

    identity = last_chunk_logits(None)
    planned = last_chunk_logits(planner)
    moved = planner.totals()
    final = last_chunk_logits(None)
    runtime.expert_swaps = planner
    logger.info(
        f"[ergo-window] replicas exact over {len(ids)} tokens: {moved}; max abs vs identity: planned "
        f"{(planned - identity).abs().max().item()}, final placement {(final - identity).abs().max().item()}"
    )
    assert moved["swaps"] + moved["copies"] > 0, "the planner moved no expert"
    assert torch.equal(planned, identity), "planned placement changed the logits"
    assert torch.equal(final, identity), "final placement changed the logits"
