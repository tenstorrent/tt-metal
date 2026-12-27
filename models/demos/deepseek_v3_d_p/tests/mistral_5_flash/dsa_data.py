# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash inputs for shared sparse MLA checks and InfiniteBench code_debug layer selection."""

import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import token_hash
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    M5_REAL_DATA_LAYERS,
    REAL_DATA_CASES,
    prefix_chunk_input,
)
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.block import FlashLayer
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.indexer import SPARSE_DISPATCH_FROM
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows, write_sharded_rows

# Retokenized GLM 5.3 prompt, including two chunks after the 512k benchmark prefix.
ROWS = 517120
PROMPT_SHA256 = "a83ce75e69bf7614bd8f88bd9b81417b9013b094ae7ce426869172a7d50c8d41"
DEPTHS = (
    61440,
    102400,
    128000,
    140800,
    153600,
    158720,
    161280,
    163840,
    168960,
    179200,
    192000,
    204800,
    225280,
    256000,
    320000,
    384000,
    460800,
    512000,
    514560,
)


def check_tokens(tokens):
    if len(tokens) != ROWS or token_hash(tokens) != PROMPT_SHA256:
        raise ValueError("Expected the first 517,120 Flash tokens of code_debug")


def representatives(counts):
    """Rank by mean distinct historical rows per destination. Break ties by layer ID."""
    if set(counts) != set(FlashConfig.DSA_LAYERS) or any(len(rows) != 16 for rows in counts.values()):
        raise ValueError("Expected all 12 DSA layers and 16 chip counts per layer")
    order = sorted(counts, key=lambda i: (sum(counts[i]), i))
    return {"median": order[len(order) // 2], "max": order[-1]}


def flash_chunks(mesh, request, rotated_lengths):
    """Real Flash projections and two slots for the sparse MLA rotated-chunk suite."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import assert_index_selection
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import make_hidden
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.dsa_attention import FlashDsa
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_cache import AttentionCache
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host

    from .mesh import check_block

    layer, extent = FlashConfig.DSA_LAYERS[0], 2 * CHUNK
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage(KvLayout(ref.cfg, [layer], extent, slots=2), forward_chunks=1)
    block = FlashDsa(mesh, ref.cfg, ref.w[layer], layer, stage)
    request.addfinalizer(block.release_sparse_mla_overlap_manager)
    cache, control = [AttentionCache.allocate(mesh, stage) for _ in range(2)]
    assert block.indexer._idx_wq_b.dtype == block.indexer._idx_wk.dtype == ttnn.bfloat16
    assert cache.kvpe.storage.dtype == ttnn.fp8_e4m3 and cache.kvpe.storage.layout == ttnn.ROW_MAJOR_LAYOUT
    assert cache.index_key.dtype == ttnn.bfloat8_b and cache.index_key.layout == ttnn.TILE_LAYOUT

    def pages(c, slot):
        kv, index = (striped_cache_to_host(t, mesh, sp_axis=0)[slot] for t in (c.kvpe.storage, c.index_key))
        return kv.contiguous().view(torch.uint8), index.float()

    def run(dev, ordered, start, end):
        if end - start == CHUNK and slot == 1 and start < CHUNK:
            # Before packing, each chip must hold its own 160 rows in SP-major, TP-minor order.
            composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1))
            q, kv = block._project(dev)
            query, vk = (ttnn.to_torch(t, mesh_composer=composer).reshape(16, 160, -1) for t in (q, kv))
            ttnn.deallocate(q)
            ttnn.deallocate(kv)
            for key, actual in zip(("wq", "wv", "wk"), (query, *vk.chunk(2, dim=-1)), strict=True):
                want = ordered.float() @ ref.w[layer][f"attention.{key}.weight"].T.float()
                check_block(key, actual, want.view_as(actual), pcc=0.995, slice_dim=0)

        # Check the direct owner writes against the former TP gather on all 16 chips.
        full = end - start == CHUNK and start % CHUNK == 0
        with patch.object(block, "_direct_kv_write", False):
            ttnn.deallocate(block.write_kv(dev, control, slot, start, end))
        if full:
            with patch.object(block.indexer, "_sequence_sharded_keys", False):
                block.indexer.write_k(
                    dev, CHUNK // 4, start, cache_user_id=slot, index_kbuf=control.index_key, actual_end=end
                )
        with selected_rows(block if full else None) as picks:
            out = block(dev, cache, slot=slot, start=start, end=end)
        x = hidden[start:end].float()
        ctx = ref.chunk_context(layer, start, end - start, state)
        ids = ref.component(layer, "indexer")(ctx, x)
        expected = ref.component(layer, "attention")(ctx, x, ids)
        kv, index = pages(cache, slot)
        previous_kv, previous = pages(control, slot)
        assert torch.equal(kv, previous_kv)
        if picks:
            assert picks[0].dtype == ttnn.uint32
            recall = assert_index_selection(
                ids, global_ids(mesh, picks.pop()).reshape(CHUNK, -1), start_pos=start, recall_threshold=0.95
            )
            assert recall.min() >= 0.925
            rows = previous.norm(dim=-1)
            assert int((rows > 0).sum()) == end
            assert torch.equal(index[rows == 0], previous[rows == 0])
            assert ((index - previous).norm(dim=-1) / rows.clamp_min(1e-12)).max() <= 0.10
            assert torch.corrcoef(torch.stack([index.flatten(), previous.flatten()]))[0, 1] >= 0.99
        assert all(torch.equal(a, b) for a, b in zip(untouched, pages(cache, 1 - slot), strict=True))
        # On a recycled slot clear to the next 128-token boundary without erasing later rows.
        if end in (3232, 641):
            cut, stop = (192, 288) if end == 3232 else (1, 128)
            for tensor in (kv, index):
                stripe = tensor.chunk(16)[4]
                assert stripe[cut - 1].count_nonzero() and not stripe[cut:stop].count_nonzero()
                assert stripe[stop].count_nonzero()

        return out, expected

    for i, (slot, lengths) in enumerate([(1, [CHUNK, CHUNK]), (1, rotated_lengths), (0, [CHUNK]), (0, [641])]):
        hidden = make_hidden(sum(lengths), ref.H, seed=923 + i)[0]
        state = ref.new_state(extent)
        untouched = [t.clone() for t in pages(cache, 1 - slot)]
        yield hidden, lengths, run


def check_dispatch_boundaries(att, cache, expect_error):
    """Reuse the trace test's live 1M prefix to probe a rotated gather and the final partial page."""
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device

    mesh = att.mesh
    join = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    x = torch.randn(1, 1, CHUNK, 5632, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(999))
    dev = chunk_to_device(mesh, x, (2, 3))
    # Last rotated gather. Fix the IDs so dispatch cannot break top-k ties differently.
    start = SPARSE_DISPATCH_FROM - CHUNK_START_ALIGN
    end = start + CHUNK
    assert not att._full_layer_dispatches(start, None)
    with selected_rows(att) as rows:
        gathered = att(dev, cache, slot=0, start=start, end=end)
    with patch.object(att.indexer, "finalize_distribution", lambda *_: rows[0]):
        dispatched = att._forward(dev, cache, 0, start, end, None, compact=True)
    for a, b in zip(ttnn.get_device_tensors(gathered), ttnn.get_device_tensors(dispatched), strict=True):
        torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), atol=0, rtol=0)
    ttnn.deallocate(gathered)
    ttnn.deallocate(dispatched)
    # Leave slot 1's prefix intact. Serving reserves 64 tokens, a direct request can use the full slot.
    tail = DEPTH - DEPTH % CHUNK
    for end in (DEPTH + 1, tail + CHUNK):
        with expect_error(ValueError, "Invalid DSA prefix"):
            att(dev, cache, slot=1, start=tail, end=end)
    ttnn.deallocate(dev)
    expected = None
    for end in (DEPTH, DEPTH - 64, DEPTH):
        count = end - tail
        padded = x.clone()
        padded[:, :, count:] = 17 if expected is None else -23
        dev = chunk_to_device(mesh, padded, (2, 3))
        with selected_rows(att) as picked:
            result = att(dev, cache, slot=1, start=tail, end=end)
        actual = ttnn.to_torch(result, mesh_composer=join).reshape(CHUNK, -1)[:count].clone()
        ids = global_ids(mesh, picked.pop()).reshape(CHUNK, -1)[:count]
        ttnn.deallocate(result)
        ttnn.deallocate(dev)
        assert (ids >= 0).all() and (ids <= torch.arange(tail, end)[:, None]).all()
        assert (ids.sort(1).values.diff(dim=1) > 0).all() and ids.min() < tail - CHUNK
        assert torch.isfinite(actual).all() and actual.abs().max() > 0
        if expected is None:
            expected, expected_ids = actual, ids
        torch.testing.assert_close(ids, expected_ids[:count], atol=0, rtol=0)
        torch.testing.assert_close(actual, expected[:count], atol=0, rtol=0)


def input_dir(root, layer):
    return root / "decoder_io" / f"attention_input_layer_{layer}"


def selected_file(root, layer, start):
    return root / "selected" / f"{start}-L{layer}.safetensors"


@contextmanager
def selected_rows(attention, *, expected=1):
    """Keep the eager global IDs until the overlap manager has joined. No hooks during timing."""
    outputs = []
    if attention is None:
        yield outputs
        return
    finalize = attention.indexer.finalize_distribution

    def observe(*args, **kwargs):
        ids = finalize(*args, **kwargs)
        outputs.append(ids)
        return ids

    with patch.object(attention.indexer, "finalize_distribution", observe):
        yield outputs
    assert len(outputs) == expected


def dsa_row_counts(indices, prior_kv):
    """Count rows the Flash planner deduplicates on each 4×4 destination.

    Use the eager layer's global top-k, before compact renumbering. Owner i
    holds every sixteenth stripe, starting with stripe i. The matrix counts
    compact rows per (destination, owner). Multicast shares links, so its
    column sums describe demand, not bytes read from DRAM or sent on wire.
    """
    if type(prior_kv) is not int or prior_kv < 0 or prior_kv % CHUNK or prior_kv + CHUNK > DEPTH:
        raise ValueError("Expected a complete aligned F1 chunk within 1M")
    chips, k = 16, 2048
    stripe = CHUNK // chips
    ids = np.asarray(indices)
    if ids.shape != (chips, stripe, k) or ids.dtype != np.int32:
        raise ValueError("Expected signed int32 top-k on 16 chips with -1 for padding")
    requests = np.zeros(prior_kv + CHUNK, dtype=np.uint16)
    history, current, demand = [], [], []
    for dest, group in enumerate(ids):
        end = prior_kv + dest * stripe + np.arange(1, stripe + 1)
        if (group < -1).any() or (group >= end[:, None]).any():
            raise ValueError(f"Invalid or noncausal top-k on chip {dest}")
        if not np.array_equal((group >= 0).sum(axis=1), np.minimum(k, end)):
            raise ValueError(f"Incomplete top-k on chip {dest}")
        ordered = np.sort(group, axis=1)
        if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
            raise ValueError(f"Repeated top-k row within one query on chip {dest}")
        unique = np.unique(group[group >= 0])
        requests[unique] |= 1 << dest
        historical = int((unique < prior_kv).sum())
        history.append(historical)
        current.append(len(unique) - historical)
        demand.append(np.bincount((unique // stripe) % chips, minlength=chips))
    result = dict(
        historical=history,
        current=current,
        owner_rows=np.stack(demand).tolist(),
        global_distinct=int(np.count_nonzero(requests)),
    )
    return result


def global_ids(mesh, indices):
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(0, 1))
    return ttnn.to_torch(indices, mesh_composer=composer).reshape(16, 160, 2048).int().contiguous()


@contextmanager
def transport_traces(att, run):
    """Capture both production paths over the same cache, input and device scalars."""
    mesh, planner = att.mesh, att._dispatch
    initial = planner.full_layers_dispatch
    with ExitStack() as stack:
        traces = {}
        for flag in (True, False):
            planner.full_layers_dispatch = flag
            try:
                trace = TracedStep(
                    mesh, run, attach=att.set_trace_controller, detach=lambda: att.set_trace_controller(None)
                )
                traces[flag] = stack.enter_context(trace).capture()
                # Every replay overwrites its output. Keep both cache buffers tracked.
                acknowledge_corruptible(trace.output)
            finally:
                planner.full_layers_dispatch = initial
                att.set_trace_controller(None)
        yield traces


def capture(runtime, rank, send, source, root):
    """Run once with the eager F1 launcher. Inputs are in global sequence order for aligned full chunks."""
    prompt = json.loads((source / "metadata.json").read_text())
    tokens = prompt["token_ids"][:ROWS]
    check_tokens(tokens)
    if rank == 0:
        (root / "selected").mkdir(parents=True)
    ttnn.distributed_context_barrier()
    original = FlashLayer._attention
    mesh = runtime.mesh_device
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))

    def observe(layer, x, state, chunk, *args, **kwargs):
        if not layer.dsa:
            return original(layer, x, state, chunk, *args, **kwargs)
        start = chunk.actual_start
        assert start % CHUNK == 0 and chunk.actual_end == start + CHUNK
        folder = input_dir(root, layer.layer)
        rows = ttnn.to_torch(x, mesh_composer=composer).reshape(CHUNK, FlashConfig.EMB_SIZE)
        assert rows.dtype == torch.bfloat16 and torch.isfinite(rows).all()
        write_sharded_rows(folder, folder.name, start, rows)
        if start not in DEPTHS:
            return original(layer, x, state, chunk, *args, **kwargs)
        with selected_rows(layer.attention) as picks:
            out = original(layer, x, state, chunk, *args, **kwargs)
        save_file({"ids": global_ids(mesh, picks[0])}, selected_file(root, layer.layer, start))
        return out

    with patch.object(FlashLayer, "_attention", observe):
        for i, start in enumerate(range(0, ROWS, CHUNK)):
            send(i, start, tokens[start : start + CHUNK])
            ttnn.synchronize_device(mesh)
            assert all(j == i for j in ttnn.distributed_context_allgather_int(i))
    ttnn.distributed_context_barrier()
    if rank == 0:
        metadata = dict(
            token_ids=tokens,
            source=prompt["derived_from"],
            token_ids_sha256=PROMPT_SHA256,
            rows=ROWS,
            block=CHUNK,
            depths=DEPTHS,
            model="mistral_5_flash",
        )
        (root / "metadata.json").write_text(json.dumps(metadata))


class FlashInputs:
    """Implements the sparse MLA prefix_chunk_input real-data interface."""

    def __init__(self, root, layer):
        self.root, self.layer = Path(root), layer
        metadata = json.loads((self.root / "metadata.json").read_text())
        check_tokens(metadata["token_ids"])
        self.folder = input_dir(self.root, layer)

    def layer_input(self, config, start, end):
        x = read_sharded_rows(self.folder, self.folder.name, start, end)
        assert x.shape == (end - start, config.hidden_size) and torch.isfinite(x).all()
        return x[None, None].bfloat16()

    def selection(self, start):
        return load_file(selected_file(self.root, self.layer, start))["ids"]


def prefix_steps(att, cache, slot, starts, source=None):
    """Advance one cache with the shared MLA generator, independent of the transport under test."""
    config = SimpleNamespace(hidden_size=FlashConfig.EMB_SIZE)
    direction = None if source else torch.randn(config.hidden_size, generator=torch.Generator().manual_seed(999))
    for pos in range(0, starts[-1] + CHUNK, CHUNK):
        x = prefix_chunk_input(
            att.mesh, config, pos, chunk=CHUNK, shard_dims=[-2, -1], real_data=source, prompt_direction=direction
        )
        if pos in starts:
            yield pos, x
        if pos != starts[-1]:
            # Rewrite measured rows too. The next probe must not depend on the last trace replay.
            att.indexer.write_k(
                x, CHUNK // 4, pos, cache_user_id=slot, index_kbuf=cache.index_key, actual_end=pos + CHUNK
            )
            ttnn.deallocate(att.write_kv(x, cache, slot, pos, pos + CHUNK))
        ttnn.deallocate(x)


def flash_prefixes(mesh, request, i, starts, *, synthetic=False, crossover=False):
    """Advance one cache per layer and input source. Only prefix writes run between probes."""
    import pytest

    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.dsa_attention import FlashDsa
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_cache import AttentionCache
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

    if not synthetic and not (root := os.environ.get("M5_DSA_TRACE")):
        pytest.skip("Set M5_DSA_TRACE to the 517,120-token Flash code_debug capture")
    require_high_power(f"mistral_5_flash sparse MLA Galaxy 4x4 L{i} starts={starts}")
    source = None if synthetic else FlashInputs(Path(root), i)
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[i])
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, i // 26, forward_chunks=1, users=FlashConfig.MAX_USERS)
    layout = stage.layout
    slot = stage.token_slots() - 1
    att = FlashDsa(mesh, ref.cfg, ref.w[i], i, stage)
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    assert att._dispatch is not None and att.local == layout.dsa.index(i)
    cache = AttentionCache.allocate(mesh, stage)
    if crossover:
        # Only the forced HBAG control needs the longer buffer. Reserve once before first use.
        att.tt_ccl.reserve_mla_sparse_kv_gather_rows(**att._sparse_kv_gather_spec, rows=starts[-1] + CHUNK)
    request.addfinalizer(lambda: setattr(att._dispatch, "full_layers_dispatch", False))
    for pos, x in prefix_steps(att, cache, slot, starts, source):
        words = (slot, pos, pos + CHUNK)
        metadata = tuple(_metadata_msg(mesh, (w,)) for w in words), _metadata_msg(mesh, words)
        step = partial(att, x, cache, slot=0, start=0, end=CHUNK, device_chunk=metadata)
        yield att, source, cache, slot, x, step


def flash_real_cases(mesh, request, layer, depths):
    """Build one prefix, then check the saved IDs and host-addressed result before timing each probe."""
    starts = [REAL_DATA_CASES[d] for d in depths]
    probes = flash_prefixes(mesh, request, M5_REAL_DATA_LAYERS[layer], starts)
    for depth, start, (att, source, cache, slot, x, step) in zip(depths, starts, probes, strict=True):
        with selected_rows(att) as selected:
            ref = att(x, cache, slot=slot, start=start, end=start + CHUNK)
        ids = global_ids(mesh, selected.pop())
        torch.testing.assert_close(ids, source.selection(start), rtol=0, atol=0)
        counts = dsa_row_counts(ids.numpy(), start)["historical"]
        att._dispatch.full_layers_dispatch = att._full_layer_dispatches(start, None)
        actual = step()
        for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(ref), strict=True):
            torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), atol=0, rtol=0)
        ttnn.deallocate(actual)
        ttnn.deallocate(ref)
        yield depth, SimpleNamespace(
            mla=att, forward=lambda _, run=step: run(), historical_rows=counts, distinct_historical_rows_chip0=counts[0]
        ), "pretrained"


def distributions(root):
    """Dump original absolute IDs as per-chip counts, before KV dispatch renumbers the indices."""
    inputs = {i: FlashInputs(root, i) for i in FlashConfig.DSA_LAYERS}
    for start in DEPTHS:
        counts = {}
        for i, source in inputs.items():
            ids = source.selection(start).numpy()
            row = dsa_row_counts(ids, start)
            counts[i] = row["historical"]
            print(json.dumps(dict(layer=i, start=start, ids=hashlib.sha256(ids).hexdigest(), **row)))
        print(json.dumps(dict(start=start, **representatives(counts))))


if __name__ == "__main__":
    import sys

    distributions(Path(sys.argv[1]))
