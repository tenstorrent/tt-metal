# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash inputs for shared sparse MLA checks and InfiniteBench code_debug layer selection."""

import hashlib
import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import (
    dsa_row_counts,
    global_ids,
    selected_rows,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import REAL_DATA_CASES, prefix_steps
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH, SPARSE_DISPATCH_FROM
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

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


# Retokenized GLM 5.3 prompt, including two chunks after the 512k benchmark prefix.
M5_CAPTURE_ROWS = 517120
M5_PROMPT_SHA256 = "a83ce75e69bf7614bd8f88bd9b81417b9013b094ae7ce426869172a7d50c8d41"


class FlashInputs:
    """Implements the sparse MLA prefix_chunk_input real-data interface."""

    def __init__(self, root, layer):
        self.root, self.layer = Path(root), layer
        metadata = json.loads((self.root / "metadata.json").read_text())
        from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import token_hash

        tokens = metadata["token_ids"]
        if len(tokens) != M5_CAPTURE_ROWS or token_hash(tokens) != M5_PROMPT_SHA256:
            raise ValueError("Expected the first 517,120 Flash tokens of code_debug")
        self.folder = self.root / "decoder_io" / f"attention_input_layer_{layer}"

    def layer_input(self, config, start, end):
        x = read_sharded_rows(self.folder, self.folder.name, start, end)
        assert x.shape == (end - start, config.hidden_size) and torch.isfinite(x).all()
        return x[None, None].bfloat16()

    def selection(self, start):
        return load_file(self.root / "selected" / f"{start}-L{self.layer}.safetensors")["ids"]

    def probes(self, mesh, request, depths):
        """Build one prefix, then check the saved IDs and host-addressed result before timing each probe."""
        starts = [REAL_DATA_CASES[d] for d in depths]
        probes = prefixes(mesh, request, self.layer, starts, source=self)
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
                mla=att,
                forward=lambda _, run=step: run(),
                historical_rows=counts,
                distinct_historical_rows_chip0=counts[0],
            ), "pretrained"


def prefixes(mesh, request, i, starts, *, source=None, crossover=False):
    """Advance one cache per layer and input source. Only prefix writes run between probes."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import metadata_msg
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import LAYERS_PER_STAGE, FlashStage
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

    require_high_power(f"mistral_5_flash sparse MLA Galaxy 4x4 L{i} starts={starts}")
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[i])
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, i // LAYERS_PER_STAGE, forward_chunks=1, users=FlashConfig.MAX_USERS)
    layout = stage.layout
    slot = stage.token_slots() - 1
    att = stage.direct_mqa(mesh, ref.cfg, ref.w[i], i)
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    assert att._dispatch is not None and att.local == layout.dsa.index(i)
    cache = stage.allocate_caches(mesh, attention_only=True)
    if crossover:
        # Only the forced HBAG control needs the longer buffer. Reserve once before first use.
        att.tt_ccl.reserve_mla_sparse_kv_gather_rows(**att._sparse_kv_gather_spec, rows=starts[-1] + layout.chunk)
    request.addfinalizer(lambda: setattr(att._dispatch, "full_layers_dispatch", False))
    for pos, x in prefix_steps(att, cache, slot, starts, source):
        words = (slot, pos, pos + layout.chunk)
        metadata = tuple(metadata_msg(mesh, (w,)) for w in words), metadata_msg(mesh, words)
        step = partial(att, x, cache, slot=0, start=0, end=layout.chunk, device_chunk=metadata)
        yield att, source, cache, slot, x, step


def rotated_chunks(mesh, request, rotated_lengths, *, migration):
    """Real Flash projections and two slots for the sparse MLA rotated-chunk suite."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import assert_index_selection
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import make_hidden
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, FlashStage
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host
    from tt_py_test_utils_common.measure.accuracy import assert_accurate

    extent = 2 * CHUNK
    if migration:
        from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
        from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_reader

        cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
        stage = FlashStage.build(cfg, int(os.getenv("M5_RANK", "0")), forward_chunks=1, users=2)
        layer = stage.layout.dsa[-1]
    else:
        layer = FlashConfig.DSA_LAYERS[0]
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    if not migration:
        stage = FlashStage(KvLayout(ref.cfg, [layer], extent, slots=2), forward_chunks=1)
    block = stage.direct_mqa(mesh, ref.cfg, ref.w[layer], layer)
    request.addfinalizer(block.release_sparse_mla_overlap_manager)

    def reference(x, state, start, chosen=None):
        ctx = ref.chunk_context(layer, start, len(x), state)
        ids = ref.component(layer, "indexer")(ctx, x)
        attend = ref.component(layer, "attention")
        expected = attend(ctx, x, ids)
        if chosen is not None:
            # Separate key selection from attention on the migrated rows. The ordinary
            # rotated case still checks the combined output against the independent top-k.
            if start + len(x) > ids.shape[1]:
                recall = assert_index_selection(ids, chosen, start_pos=start, recall_threshold=0.95)
                assert recall.min() >= 0.925
                matched = attend(ctx, x, chosen)
                assert_accurate(expected, matched, name="top-k effect", pcc_threshold=0.99, nrmse_threshold=0.10)
                expected = matched
            else:
                assert torch.equal(ids.sort(1).values, chosen.sort(1).values)
        return expected, ids

    if migration:
        cache = stage.allocate_caches(mesh)
        read = flash_stage_reader(mesh, stage, cache, ref.cfg)
        saved = {}
        states = [ref.new_state(extent) for _ in range(2)]

        def migrate(dev, ordered, start, end):
            from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_chip_positions

            with selected_rows(block) as picks:
                out = block(dev, cache, slot=slot, start=start, end=end)
            order = torch.tensor(rotated_chip_positions(start, 4, CHUNK // 4)).flatten().argsort()[: end - start]
            chosen = global_ids(mesh, picks.pop()).reshape(CHUNK, -1)[order]
            expected, _ = reference(hidden[: end - start].float(), states[slot], start, chosen)
            ttnn.synchronize_device(mesh)
            actual = read(layer, slot, end)
            want = ref.state_tensors(states[slot], layer, end)
            assert actual.keys() == want.keys()
            for name, x in actual.items():
                assert torch.isfinite(x).all() and (x.float() - want[name]).norm() < 0.10 * want[name].norm(), name
            if 1 - slot in saved:
                length, other = saved[1 - slot]
                for name, x in read(layer, 1 - slot, length).items():
                    assert torch.equal(x, other[name]), name
            saved[slot] = end, actual
            return out, expected

        generator = torch.Generator().manual_seed(45)
        first, full, tail = rotated_lengths
        for slot, start, length in ((1, 0, full), (0, 0, first), (0, first, full), (1, full, tail), (0, 0, 1)):
            hidden = torch.randn(CHUNK, ref.H, generator=generator, dtype=torch.bfloat16)
            yield dict(hidden=hidden, lengths=[length], forward=migrate, pad=None, offset=start)
        return

    cache, control = [stage.allocate_caches(mesh, attention_only=True) for _ in range(2)]
    assert block.indexer._idx_wq_b.dtype == block.indexer._idx_wk.dtype == ttnn.bfloat16
    assert cache.kvpe.storage.dtype == ttnn.fp8_e4m3 and cache.kvpe.storage.layout == ttnn.ROW_MAJOR_LAYOUT
    assert cache.index.dtype == ttnn.bfloat8_b and cache.index.layout == ttnn.TILE_LAYOUT

    def pages(c, slot):
        kv, index = (striped_cache_to_host(t, mesh, sp_axis=0)[slot] for t in (c.kvpe.storage, c.index))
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
                assert_accurate(
                    want.view_as(actual).float(),
                    actual.float(),
                    name=key,
                    pcc_threshold=0.995,
                    nrmse_threshold=0.10,
                    slice_dim=0,
                )

        # Check the direct owner writes against the former TP gather on all 16 chips.
        full = end - start == CHUNK and start % CHUNK == 0
        with patch.object(block, "_direct_kv_write", False):
            ttnn.deallocate(block.write_kv(dev, control, slot, start, end))
        if full:
            with patch.object(block.indexer, "_sequence_sharded_keys", False):
                block.indexer.write_k(
                    dev, CHUNK // 4, start, cache_user_id=slot, index_kbuf=control.index, actual_end=end
                )
        with selected_rows(block if full else None) as picks:
            out = block(dev, cache, slot=slot, start=start, end=end)
        expected, ids = reference(hidden[start:end].float(), state, start)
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
        return out, expected

    for i, (slot, lengths) in enumerate([(1, [CHUNK, CHUNK]), (1, rotated_lengths), (0, [CHUNK]), (0, [641])]):
        hidden = make_hidden(sum(lengths), ref.H, seed=923 + i)[0]
        state = ref.new_state(extent)
        untouched = [t.clone() for t in pages(cache, 1 - slot)]
        yield dict(hidden=hidden, lengths=lengths, forward=run, pad=1)


def representatives(counts):
    """Rank by mean distinct historical rows per destination. Break ties by layer ID."""
    if set(counts) != set(FlashConfig.DSA_LAYERS) or any(len(rows) != 16 for rows in counts.values()):
        raise ValueError("Expected all 12 DSA layers and 16 chip counts per layer")
    order = sorted(counts, key=lambda i: (sum(counts[i]), i))
    return {"median": order[len(order) // 2], "max": order[-1]}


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
