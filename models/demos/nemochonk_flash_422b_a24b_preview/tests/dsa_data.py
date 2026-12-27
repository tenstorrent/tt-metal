# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash inputs for shared sparse MLA checks and InfiniteBench code_debug layer selection."""

import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import prefix_chunk_input
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows, write_sharded_rows

from ..reference.golden import token_hash
from ..scripts.operation_cost import dsa_row_counts
from ..tt.layer import FlashLayer
from ..tt.model_config import FlashConfig
from ..tt.stage import CHUNK
from .perf.projection_plans import selected_rows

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
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import assert_index_selection
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import make_hidden
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host

    from ..reference.model import NemoChonkReference
    from ..tt.dsa_attention import FlashDsa
    from ..tt.kv_cache import AttentionCache
    from .mesh import check_block

    layer, extent = FlashConfig.DSA_LAYERS[0], 2 * CHUNK
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    block = FlashDsa(
        mesh, ref.cfg, ref.w[layer], layer_idx=layer, first_layer_idx=layer, layer_num=1, seq_len=extent, slots=2
    )
    request.addfinalizer(block.release_sparse_mla_overlap_manager)
    cache, control = [AttentionCache.allocate(mesh, extent=extent, layers=1, slots=2) for _ in range(2)]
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


def input_dir(root, layer):
    return root / "decoder_io" / f"attention_input_layer_{layer}"


def selected_file(root, layer, start):
    return root / "selected" / f"{start}-L{layer}.safetensors"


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
