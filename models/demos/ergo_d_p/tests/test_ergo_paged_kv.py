# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Paged global-layer KV on the Ergo prefill mesh: the ring SDPA read through a page table against the unpaged cache.

A pool is a cache whose "users" are blocks of one prefill chunk (5,120 tokens, 1,280 rows a chip) holding every
global layer, so ``allocate_kv_cache`` builds both and ``write_kv_chunk`` fills both: the unpaged cache at (slot,
chunk start), the pool at (physical block, 0). The ring SDPA then runs every chunk of every slot on both with the
same Q and metadata, and the paged output must match the unpaged one. The global SDPA reads 1,024-row K chunks,
which do not divide a block, so its reads cross block edges; two slots with interleaved blocks check that a slot
reads only its own. The traced case replays one capture after rewriting the page table, so the replay must read
the table's new rows.

The full-model case prefills a 100K-token document twice through the production bounded cache, unpaged and then with
the global layers paged over shuffled blocks of one backing slot (``GptOssKVCache.bind_block`` per chunk, as the
runtime does), and the last position's logits must agree: same top-1 token, logits PCC at least ``PAGED_PCC``.

The partial-block case runs the shipped runtime (first ``PARTIAL_LAYERS`` layers, two global) on prompts cut where
tt-d-gen cuts a P/D handoff, ``floor((L - 1) / 64) * 64``, so the last chunk ends inside its block. Paged and
unpaged must hold byte-equal global-layer KV over [0, cut) and equal window rings after that chunk.
"""

import json
from dataclasses import replace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.deepseek_v3_d_p.tt.mla.rope import write_chunk_metadata
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    CHUNK_SIZE,
    DEVICE_PARAMS,
    MESH_SHAPE,
    MODEL_DIR,
    TOPOLOGY,
    TRACE_REGION_SIZE,
    TTFT_DOC,
    Prefill,
    pcc,
)
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import _chunk, _runtime
from models.demos.ergo_d_p.tests.test_ergo_users_probe import _params
from models.demos.ergo_d_p.tt.attention import sdpa_program_config
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.model import ErgoModel, allocate_chunk_metadata
from models.demos.gpt_oss_d_p.tt.attention import allocate_kv_cache, write_kv_chunk
from models.demos.gpt_oss_d_p.tt.attention.dense_sp import dense_sp_attention
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager
from models.demos.gpt_oss_d_p.utils.general_utils import get_default_num_links

HEAD_DIM = 128
Q_HEADS = 64
KV_HEADS = 8
SLOTS = 2
LAYERS = 2
CHUNKS = 4
# Exact equality is expected: both reads see the same bytes in the same order.
PAGED_PCC = 0.99999
DOCUMENT_TOKENS = 100_000


def _table(kind: str) -> torch.Tensor:
    """[SLOTS, CHUNKS] int32 page table over SLOTS * CHUNKS blocks; the trash block is the pool's last."""
    blocks = torch.arange(SLOTS * CHUNKS, dtype=torch.int32)
    if kind == "shuffled":
        blocks = blocks[torch.randperm(SLOTS * CHUNKS, generator=torch.Generator().manual_seed(7))]
    return blocks.reshape(SLOTS, CHUNKS)


class PagedRing:
    """An unpaged cache and a block pool holding the same chunks, and the ring SDPA over either."""

    def __init__(self, mesh_device, table: torch.Tensor):
        self.mesh_device = mesh_device
        self.rows, self.cols = tuple(mesh_device.shape)
        self.capacity = CHUNKS * CHUNK_SIZE
        self.ccl = CCLManager(mesh_device, num_links=get_default_num_links(mesh_device), topology=TOPOLOGY)
        self.kv = allocate_kv_cache(
            mesh_device, num_layers=LAYERS, max_seq_len=self.capacity, num_users=SLOTS, head_dim=HEAD_DIM
        )
        self.pool = allocate_kv_cache(
            mesh_device, num_layers=LAYERS, max_seq_len=CHUNK_SIZE, num_users=SLOTS * CHUNKS + 1, head_dim=HEAD_DIM
        )
        self.table = table
        self.page_table = ttnn.from_torch(
            table,
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.metadata = allocate_chunk_metadata(mesh_device)
        self.program = sdpa_program_config(mesh_device, True, Q_HEADS // self.cols, CHUNK_SIZE // self.rows)
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
        )

    def shard(self, x: torch.Tensor) -> ttnn.Tensor:
        """[1, heads, CHUNK_SIZE, HEAD_DIM] with the sequence over the SP rows and heads over the TP columns."""
        return ttnn.from_torch(
            x,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=(self.rows, self.cols), dims=(2, 1)),
        )

    def write_chunk(self, slot: int, chunk: int) -> None:
        """Random K/V for every layer of one chunk into the cache and into the slot's block of the pool."""
        for layer in range(LAYERS):
            k, v = (torch.randn(1, KV_HEADS, CHUNK_SIZE, HEAD_DIM) for _ in range(2))
            for cache, slot_idx, start in (
                (self.kv, slot, chunk * CHUNK_SIZE),
                (self.pool, int(self.table[slot, chunk]), 0),
            ):
                tt_k, tt_v = self.shard(k), self.shard(v)
                write_kv_chunk(cache, tt_k, tt_v, slot_idx=slot_idx, layer_idx=layer, kv_actual=start, sp_axis=0)
                tt_k.deallocate(True)
                tt_v.deallocate(True)

    def point(self, slot: int, chunk: int) -> None:
        """Metadata for chunk ``chunk`` of ``slot``."""
        start = chunk * CHUNK_SIZE
        write_chunk_metadata(
            self.metadata,
            (slot, start, start + CHUNK_SIZE),
            hf_config=None,
            mesh_device=self.mesh_device,
            chunk_size_global=CHUNK_SIZE,
        )

    def attend(self, q: ttnn.Tensor, layer: int, paged: bool) -> ttnn.Tensor:
        cache = self.pool if paged else self.kv
        return dense_sp_attention(
            q,
            cache.k,
            cache.v,
            kv_actual=self.metadata.actual_start,
            logical_n=self.capacity,
            n_kv=KV_HEADS,
            cache_global=self.capacity,
            head_dim=HEAD_DIM,
            mesh_device=self.mesh_device,
            ccl_manager=self.ccl,
            program_config=self.program,
            compute_kernel_config=self.compute,
            scale=HEAD_DIM**-0.5,
            cluster_axis=0,
            slot_idx=self.metadata.slot_id,
            layer_idx=layer,
            num_layers=LAYERS,
            page_table=self.page_table if paged else None,
        )

    def gather(self, out: ttnn.Tensor) -> torch.Tensor:
        return ttnn.to_torch(
            out,
            mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh_device, mesh_shape=(self.rows, self.cols), dims=(2, 1)),
        ).float()


def _check(name: str, unpaged: torch.Tensor, paged: torch.Tensor) -> None:
    value = pcc(name, unpaged, paged)
    logger.info(f"[ergo-pf] {name} bit_exact={torch.equal(unpaged, paged)}")
    assert value >= PAGED_PCC, f"{name}: paged pcc {value:.6f} < {PAGED_PCC}"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("table_kind", ["identity", "shuffled"])
def test_ring_joint_paged_matches_unpaged(mesh_device, device_params, table_kind):
    """Every chunk of two slots, every layer: the paged ring SDPA output equals the unpaged one."""
    torch.manual_seed(0)
    ring = PagedRing(mesh_device, _table(table_kind))
    for chunk in range(CHUNKS):
        for slot in range(SLOTS):
            ring.write_chunk(slot, chunk)
        for slot in range(SLOTS):
            ring.point(slot, chunk)
            for layer in range(LAYERS):
                q = ring.shard(torch.randn(1, Q_HEADS, CHUNK_SIZE, HEAD_DIM))
                unpaged = ring.gather(ring.attend(q, layer, paged=False))
                paged = ring.gather(ring.attend(q, layer, paged=True))
                q.deallocate(True)
                _check(f"{table_kind} slot{slot} chunk{chunk} layer{layer}", unpaged, paged)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": TRACE_REGION_SIZE}], indirect=True)
def test_ring_joint_paged_trace_replay(mesh_device, device_params):
    """One captured paged read replays against a rewritten page table: with the slots' rows swapped, slot s reads
    slot 1 - s's blocks, so the replay must equal the unpaged read of slot 1 - s."""
    torch.manual_seed(0)
    table = _table("shuffled")
    ring = PagedRing(mesh_device, table)
    for chunk in range(CHUNKS):
        for slot in range(SLOTS):
            ring.write_chunk(slot, chunk)
    layer, chunk = LAYERS - 1, CHUNKS - 1
    q = ring.shard(torch.randn(1, Q_HEADS, CHUNK_SIZE, HEAD_DIM))
    ring.point(0, chunk)
    ring.attend(q, layer, paged=True).deallocate(True)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = ring.attend(q, layer, paged=True)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    swapped = ttnn.from_torch(
        table.flip(0).contiguous(),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    ttnn.copy_host_to_device_tensor(swapped, ring.page_table)
    for slot in range(SLOTS):
        ring.point(slot, chunk)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        paged = ring.gather(traced)
        ring.point(SLOTS - 1 - slot, chunk)
        unpaged = ring.gather(ring.attend(q, layer, paged=False))
        _check(f"replay slot{slot} reads slot{SLOTS - 1 - slot}", unpaged, paged)
    ttnn.release_trace(mesh_device, tid)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(3000)
def test_full_model_paged_matches_unpaged_100k(mesh_device, device_params):
    """A 100K-token document through all layers: paged global layers give the unpaged last-position logits."""
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:DOCUMENT_TOKENS])
    assert ids.numel() == DOCUMENT_TOKENS, f"document has only {ids.numel()} tokens"
    layers = config.num_hidden_layers
    unpaged = Prefill(mesh_device, config, DOCUMENT_TOKENS, cache_layers=layers, bounded=True)
    model = ErgoModel(mesh_device, config, ErgoCheckpoint(MODEL_DIR), unpaged.ccl, unpaged.chunk_size, CACHE_ROOT)
    width = unpaged.max_seq_len // unpaged.chunk_size
    row = torch.randperm(width, generator=torch.Generator().manual_seed(11)).tolist()
    paged = Prefill(
        mesh_device, config, DOCUMENT_TOKENS, cache_layers=layers, bounded=True, pool_slots=1, block_rows=[row]
    )

    def last_logits(prefill):
        chunks = prefill.chunks(DOCUMENT_TOKENS)
        for i, (start, end) in enumerate(chunks):
            prefill.write_metadata(start, end)
            last_chunk = i == len(chunks) - 1
            out = model.prefill_forward(
                model.embed(prefill.shard_tokens(ids, start)),
                prefill.rope,
                prefill.kv,
                prefill.metadata,
                prefill.slot_start,
                skip_lm_head=not last_chunk,
            )
            if not last_chunk:
                out.deallocate(True)
        logits = prefill.gather_rows(out, tp_sharded=True)[DOCUMENT_TOKENS - 1 - chunks[-1][0], : config.vocab_size]
        out.deallocate(True)
        return logits

    reference = last_logits(unpaged)
    result = last_logits(paged)
    _check("full model 100k last position", reference, result)
    assert int(result.argmax()) == int(reference.argmax()), "paged top-1 differs from unpaged"


# Layers 0-7: global layers 3 and 7, so local layers 4-6 see a paged global layer's output.
PARTIAL_LAYERS = 8
PARTIAL_BLOCKS = 3
# tt-d-gen's P/D cut grid.
CUT_GRID = 64


def _global_rows(cache, kv, positions, block_of) -> torch.Tensor:
    """Each global layer's K or V at ``positions`` on every chip: [chip, layer, position, head_dim]; ``block_of``
    maps a logical block to its batch block (the slot for an unpaged cache)."""
    rows, cols = MESH_SHAPE
    local = CHUNK_SIZE // rows
    n_global = sum(not sliding for sliding, _, _ in kv.layer_map)
    shards = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(cache)]
    out = []
    for chip, shard in enumerate(shards):
        r = chip // cols
        layers = []
        for ordinal in range(n_global):
            held = [p for p in positions if (p % CHUNK_SIZE) // local == r]
            batch = [block_of(p // CHUNK_SIZE) * n_global + ordinal for p in held]
            row = [p % local if kv.paged else (p // CHUNK_SIZE) * local + p % local for p in held]
            layers.append(shard[batch, 0, row])
        out.append(torch.stack(layers))
    return out


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("prompt_len", [1025, 5121, 6143], ids=["L1025", "L5121", "L6143"])
@pytest.mark.timeout(3600)
def test_partial_last_block_matches_unpaged(mesh_device, device_params, prompt_len):
    """A prompt cut mid-block: global KV over [0, cut) byte-equal and window rings equal, paged vs unpaged."""
    cut = (prompt_len - 1) // CUT_GRID * CUT_GRID
    tokens = json.loads(TTFT_DOC.read_text())["ids"][:cut]
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, PARTIAL_LAYERS, PARTIAL_BLOCKS * CHUNK_SIZE, 1)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    unpaged = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    paged = adapter.allocate_kv_cache(
        mesh_device=mesh_device, hf_config=hf_config, params=replace(params, kv_pool_slots=1)
    )
    row = [2, 0, 1]
    for caches in (unpaged, paged):
        runtime.compile(caches)
        request = {"block_table_row": row} if caches is paged else {}
        for start in range(0, cut, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, cut)
            _chunk(runtime, tokens[start:end], start, end, 0, caches, **request)
        ttnn.synchronize_device(mesh_device)
    positions = list(range(cut))
    for which in ("k", "v"):
        reference = _global_rows(getattr(unpaged[0], which), unpaged[0], positions, lambda block: 0)
        result = _global_rows(getattr(paged[0], which), paged[0], positions, lambda block: row[block])
        assert all(torch.equal(a, b) for a, b in zip(reference, result)), f"global {which} differs over [0, {cut})"
        rings = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(getattr(unpaged.rings, which))]
        paged_rings = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(getattr(paged.rings, which))]
        assert all(torch.equal(a, b) for a, b in zip(rings, paged_rings)), f"window ring {which} differs at {cut}"
    logger.info(f"[ergo-pf] partial block L={prompt_len} cut={cut}: global KV byte-equal, rings equal")
