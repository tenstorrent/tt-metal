# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Post-splice embeddings on one chip and on a galaxy: TtParallelEmbedding over an expanded prompt with image rows spliced chunk by
chunk through TtPrefillRuntime._media_splice, against a torch merge and against Hugging Face minimax_m3_vl's merge; and
on a galaxy, the K and V a forward with images writes.

Run: pytest models/demos/minimax_m3/tests/unit/test_media_splice_vs_ref.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable, StoreUnreachable
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.media.plan import plan_media_splice, table_height
from models.demos.common.prefill.media.splice import MediaSpliceBuffers
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.minimax_m3.config import MeshConfig
from models.demos.minimax_m3.multimodal import format as media_format
from models.demos.minimax_m3.multimodal.stub_reader import StubEmbeddingReader
from models.demos.minimax_m3.tt import tt_prefill_runtime
from models.demos.minimax_m3.tt.attention.kv_cache import allocate_kv_caches
from models.demos.minimax_m3.tt.ccl import CCLManager
from models.demos.minimax_m3.tt.parallel_embedding import TtParallelEmbedding
from models.demos.minimax_m3.tt.runners.prefill_kv_validation import naturalize_kv_block
from models.demos.minimax_m3.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
from models.demos.minimax_m3.utils.general_utils import get_default_num_links
from models.demos.minimax_m3.utils.model_variant import load_config, with_layer_schedule
from models.demos.minimax_m3.utils.weight_conversion import convert_hf_qkv_to_meta_format_partial

from ..test_factory import parametrize_mesh_with_fabric

VOCAB, HIDDEN, CHUNK = 1024, 256, 128
IMAGE_TOKEN, VISION_START, VISION_END = 1000, 1001, 1002


class Store:
    """Serves each image's embeddings as a stored value in format.py's layout, keyed by media key."""

    def __init__(self, embs: dict):
        self.values = {key: self.value(rows) for key, rows in embs.items()}

    @staticmethod
    def value(rows: torch.Tensor) -> bytes:
        buf = memoryview(bytearray(media_format.stored_nbytes(*rows.shape)))
        media_format.Header("image").write(buf)
        media_format.embeddings(buf, rows.shape[1])[:] = rows.to(torch.bfloat16).view(torch.int16).numpy()
        return bytes(buf)

    def fetch_batch(self, requests) -> list:
        """Raises Missing for the first key it does not hold, failing the whole batch, as the store does."""
        out = []
        for media_key, offset, length in (FetchRequest(*r) for r in requests):
            if media_key not in self.values:
                raise Missing(media_key.hex())
            value = memoryview(self.values[media_key])[offset:]
            out.append(value if length == -1 else value[:length])
        return out


class SharedBufferStore(Store):
    """Like the store's reads from another host: each fetch_batch overwrites one buffer that its views point into."""

    def __init__(self, embs: dict):
        super().__init__(embs)
        self.buf = bytearray(1 << 22)
        self.calls = 0

    def fetch_batch(self, requests) -> list:
        self.calls += 1
        self.buf[:] = bytes(len(self.buf))
        views, at = [], 0
        for value in super().fetch_batch(requests):
            self.buf[at : at + len(value)] = value
            views.append(memoryview(self.buf)[at : at + len(value)])
            at += len(value)
        return views


def runtime_with(store, *, sp, chunk_size, mesh_shape, mesh_device=None, hidden=HIDDEN, shard_vocab_on_sp=True):
    return SimpleNamespace(
        config=SimpleNamespace(
            sp_factor=sp,
            chunk_size=chunk_size,
            mesh_shape=mesh_shape,
            sp_axis=0,
            tp_axis=1,
        ),
        hf_config=SimpleNamespace(hidden_size=hidden),
        media_embedding_reader=store,
        mesh_device=mesh_device,
        model=SimpleNamespace(embedding=SimpleNamespace(shard_vocab_on_sp=shard_vocab_on_sp)),
        _media_splice_buffers=None,
        _chunk_failure_sink=None,
    )


def embedding(mesh_device, table, shard_vocab_on_sp):
    mesh_shape = tuple(mesh_device.shape)
    return TtParallelEmbedding(
        mesh_device,
        VOCAB,
        HIDDEN,
        MeshConfig(mesh_shape, tp=mesh_shape[1]),
        CCLManager(mesh_device, num_links=get_default_num_links(mesh_device), topology=ttnn.Topology.Linear),
        torch_weight=table,
        dtype=ttnn.bfloat16,
        shard_vocab_on_sp=shard_vocab_on_sp,
    )


def device_tokens(mesh_device, tokens):
    return ttnn.from_torch(
        tokens.reshape(1, 1, -1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, None)),
    )


def splice_chunks(mesh_device, table, tokens, images, store, first_chunk_start, shard_vocab_on_sp=False):
    """Embeddings of tokens[first_chunk_start:] after splicing, prefilled CHUNK tokens at a time.
    images: (start, num_tokens, key) per image."""
    mesh_shape = tuple(mesh_device.shape)
    emb = embedding(mesh_device, table, shard_vocab_on_sp)
    runtime = runtime_with(
        store,
        sp=mesh_shape[0],
        chunk_size=CHUNK,
        mesh_shape=mesh_shape,
        mesh_device=mesh_device,
        shard_vocab_on_sp=shard_vocab_on_sp,
    )
    out = []
    for start in range(first_chunk_start, len(tokens), CHUNK):
        end = min(start + CHUNK, len(tokens))
        chunk_tokens = torch.zeros(CHUNK, dtype=torch.int32)
        chunk_tokens[: end - start] = tokens[start:end]
        refs = [MediaRef(0, s, s + n, key) for s, n, key in images if s < end and s + n > start]
        chunks = [PrefillChunk(0, start, end)]
        media = TtPrefillRuntime._media_splice(runtime, chunks, refs)
        x = emb.forward(
            device_tokens(mesh_device, chunk_tokens), media_fn=(lambda: media) if media is not None else None
        )
        if len(x.shape) == 3:
            x = ttnn.unsqueeze_to_4D(x)
        # Inverts activation_mapper. A replicated residual repeats hidden once per TP rank, so keep the first.
        rows = ttnn.to_torch(
            x, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_shape, dims=(2, 3))
        ).reshape(CHUNK, -1)[:, :HIDDEN]
        out.append(rows[: end - start])
        ttnn.deallocate(x)
    return torch.cat(out)


def image_mask(images, start, end):
    positions = torch.arange(start, end)
    mask = torch.zeros(end - start, dtype=torch.bool)
    for s, n, _ in images:
        mask |= (positions >= s) & (positions < s + n)
    return mask


def check(got, want, images, first_chunk_start, seq_len):
    is_image = image_mask(images, first_chunk_start, seq_len)
    assert torch.equal(got[~is_image], want[~is_image]), "a text position changed"
    assert torch.equal(got[is_image], want[is_image]), "an image row is not its embedding"


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
@pytest.mark.parametrize("sharded_residual", ["1", "0"], ids=["tp_sharded", "replicated"])
@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
@pytest.mark.parametrize(
    "seq_len,layout,first_chunk_start",
    [
        pytest.param(128, [(10, 40)], 0, id="one_image"),
        pytest.param(128, [(3, 20), (40, 30), (100, 12)], 0, id="several_images"),
        pytest.param(384, [(100, 200)], 0, id="image_across_chunks"),
        pytest.param(384, [(64, 200)], 128, id="resume_mid_image"),
        pytest.param(256, [], 0, id="text_only"),
    ],
)
def test_post_splice_embeddings(
    mesh_device, device_params, monkeypatch, sharded_residual, shard_vocab_on_sp, seq_len, layout, first_chunk_start
):
    monkeypatch.setenv("M3_SHARDED_RESIDUAL", sharded_residual)
    torch.manual_seed(0)
    table = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
    tokens = torch.randint(0, VOCAB, (seq_len,), dtype=torch.int32)
    images = [(s, n, bytes([i + 1]) * 32) for i, (s, n) in enumerate(layout)]
    embs = {key: torch.randn(n, HIDDEN).to(torch.bfloat16) for _, n, key in images}
    want = F.embedding(tokens.long(), table)
    for s, n, key in images:
        want[s : s + n] = embs[key]

    got = splice_chunks(mesh_device, table, tokens, images, Store(embs), first_chunk_start, shard_vocab_on_sp)
    check(got, want[first_chunk_start:], images, first_chunk_start, seq_len)


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
def test_packed_forward(mesh_device, device_params, shard_vocab_on_sp):
    """Two slots' chunks in one forward: each position gets its image row or its token embedding, in the
    forward's chip-major token order."""
    mesh_shape = tuple(mesh_device.shape)
    torch.manual_seed(0)
    table = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(1, CHUNK, 2 * CHUNK)]
    tokens = torch.randint(0, VOCAB, (2, CHUNK), dtype=torch.int32)
    images = {bytes([1]) * 32: (0, 10, 40), bytes([2]) * 32: (1, CHUNK + 100, 28)}
    embs = {key: torch.randn(n, HIDDEN).to(torch.bfloat16) for key, (_, _, n) in images.items()}
    refs = [MediaRef(k, s, s + n, key) for key, (k, s, n) in images.items()]
    runtime = runtime_with(
        Store(embs),
        sp=mesh_shape[0],
        chunk_size=CHUNK,
        mesh_shape=mesh_shape,
        mesh_device=mesh_device,
        shard_vocab_on_sp=shard_vocab_on_sp,
    )
    cells = pack_forward_tokens(
        [[(k, c.actual_start + i) for i in range(CHUNK)] for k, c in enumerate(chunks)],
        [c.actual_start for c in chunks],
        mesh_shape[0],
    )
    ids = torch.tensor([tokens[k, p - chunks[k].actual_start] for k, p in cells], dtype=torch.int32)
    want = F.embedding(ids.long(), table)
    for j, (k, p) in enumerate(cells):
        for key, (rk, s, n) in images.items():
            if rk == k and s <= p < s + n:
                want[j] = embs[key][p - s]

    media = TtPrefillRuntime._media_splice(runtime, chunks, refs)
    x = embedding(mesh_device, table, shard_vocab_on_sp).forward(
        device_tokens(mesh_device, ids), media_fn=lambda: media
    )
    got = ttnn.to_torch(
        x, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_shape, dims=(2, 3))
    ).reshape(len(cells), -1)[:, :HIDDEN]
    assert torch.equal(got, want)


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
def test_same_bucket_compiles_once(mesh_device, device_params, shard_vocab_on_sp):
    """Image counts that snap to the same table height reuse the program — what table_height is for.

    One 10-token image and two totalling 20 both snap to a 32-row table at sp 1, 2 and 8. Their exact
    heights differ (11 vs 21, 6 vs 11, 3 vs 4), so without the snapping the second forward would compile
    its own embedding and where."""
    torch.manual_seed(0)
    table = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
    tokens = torch.randint(0, VOCAB, (CHUNK,), dtype=torch.int32)
    one = [(10, 10, bytes([1]) * 32)]
    two = [(10, 12, bytes([2]) * 32), (40, 8, bytes([3]) * 32)]
    embs = {key: torch.randn(n, HIDDEN).to(torch.bfloat16) for _, n, key in one + two}

    splice_chunks(mesh_device, table, tokens, one, Store(embs), 0, shard_vocab_on_sp=shard_vocab_on_sp)
    entries = mesh_device.num_program_cache_entries()
    splice_chunks(mesh_device, table, tokens, two, Store(embs), 0, shard_vocab_on_sp=shard_vocab_on_sp)

    assert mesh_device.num_program_cache_entries() == entries, "a same-bucket image count recompiled"


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
def test_warm_media_leaves_nothing_to_compile(mesh_device, device_params, shard_vocab_on_sp):
    """After compile()'s media warm-up, serving images from one token up to a whole chunk compiles no program."""
    sp, chunk = mesh_device.shape[0], 2048
    torch.manual_seed(0)
    emb = embedding(mesh_device, torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16), shard_vocab_on_sp)
    sizes = [1, 50, 300, 1000, chunk - 7]
    embs = {bytes([i + 1]) * 32: torch.randn(n, HIDDEN).to(torch.bfloat16) for i, n in enumerate(sizes)}
    runtime = runtime_with(
        Store(embs),
        sp=sp,
        chunk_size=chunk,
        mesh_shape=tuple(mesh_device.shape),
        mesh_device=mesh_device,
        shard_vocab_on_sp=shard_vocab_on_sp,
    )
    runtime.make_forward_input = lambda tokens, starts: device_tokens(
        mesh_device, torch.tensor(tokens[0], dtype=torch.int32)
    )
    runtime._embed_tokens = lambda inp, media_fn: emb.forward(inp, media_fn=media_fn)
    runtime._media_splice = lambda chunks, refs, rows_of=None: TtPrefillRuntime._media_splice(
        runtime, chunks, refs, rows_of
    )
    TtPrefillRuntime._warm_media(runtime, chunk, 1)
    entries = mesh_device.num_program_cache_entries()

    chunks = [PrefillChunk(0, 0, chunk)]
    for key, rows in embs.items():
        refs = [MediaRef(0, 7, 7 + len(rows), key)]
        tokens = device_tokens(mesh_device, torch.randint(0, VOCAB, (chunk,), dtype=torch.int32))
        ttnn.deallocate(emb.forward(tokens, media_fn=lambda: runtime._media_splice(chunks, refs)))

    assert mesh_device.num_program_cache_entries() == entries, "a served image size compiled a program"


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
def test_full_size_tables_refill_in_place(mesh_device, device_params):
    """Two forwards at one table height reuse its host table. At full hidden size the table is over the 32 MB above
    which copy_host_to_device_tensor takes its pinned, blocking path where the device can pin; each forward's device
    table must hold its own image rows, on the right chip for every SP row and TP column."""
    sp, tp = tuple(mesh_device.shape)
    hidden, chunk = 6144, 4096
    chunks = [PrefillChunk(0, 0, chunk)]
    embs = {bytes([i]) * 32: torch.randn(n, hidden).to(torch.bfloat16) for i, n in ((1, 3000), (2, 2900))}
    runtime = runtime_with(
        Store(embs), sp=sp, chunk_size=chunk, mesh_shape=(sp, tp), mesh_device=mesh_device, hidden=hidden
    )
    shapes = []
    for key, rows in embs.items():
        refs = [MediaRef(0, 0, len(rows), key)]
        media = TtPrefillRuntime._media_splice(runtime, chunks, refs)
        got = ttnn.to_torch(
            media.table, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(sp, tp), dims=(0, 1))
        )
        shapes.append(got.shape)
        got = got.view(sp, tp, -1, hidden // tp).transpose(1, 2).reshape(sp, -1, hidden)
        assert got.shape[1] * sp * hidden * 2 > 32 << 20, "the table is too small to reach the pinned write path"
        assert not got[:, 0].any(), "the sentinel row must stay zero"
        u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
        for sp_row, slot, want in plan_media_splice(refs, chunks, u16, sp, chunk // sp).runs:
            assert torch.equal(
                got[sp_row, slot : slot + len(want)], torch.from_numpy(want.view(np.int16)).view(torch.bfloat16)
            )
    assert shapes[0] == shapes[1], "the two forwards must share one table height to reuse its host table"


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
def test_fixed_height_buffers_stay_put(mesh_device, device_params, shard_vocab_on_sp):
    """With fixed_height, the table's row 0 is zero once constructed, even over freed NaNs. No image, a whole-chunk
    image, a small one and none (twice) refill the same table, lookup and is_img between replays of one captured
    embedding and splice, and each replay gets only its own image rows. release_tables keeps the fixed table."""
    mesh_shape = tuple(mesh_device.shape)
    sp = mesh_shape[0]
    torch.manual_seed(0)
    table = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
    emb = embedding(mesh_device, table, shard_vocab_on_sp)
    chunks = [PrefillChunk(0, 0, CHUNK)]
    nans = torch.full((1, 2 * CHUNK, HIDDEN), float("nan"), dtype=torch.bfloat16)
    mapper = ttnn.ReplicateTensorToMesh(mesh_device)
    ttnn.deallocate(
        ttnn.from_torch(nans, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)
    )
    buffers = MediaSpliceBuffers(
        mesh_device,
        sp=sp,
        hidden=HIDDEN,
        s_total=CHUNK,
        mesh_shape=mesh_shape,
        sp_axis=0,
        tp_axis=1,
        by_position=not shard_vocab_on_sp,
        fixed_height=True,
    )
    for chip_table in ttnn.get_device_tensors(buffers.table):
        assert not ttnn.to_torch(chip_table)[..., 0, :].any(), "the fixed table's row 0 is not zero before any refill"
    addresses = lambda: [t.buffer_address() for t in (buffers.table, buffers.lookup, buffers.is_img)]
    before = addresses()
    tokens_dev = device_tokens(mesh_device, torch.zeros(CHUNK, dtype=torch.int32))
    forward = lambda: ttnn.unsqueeze_to_4D(emb.forward(tokens_dev, media_fn=lambda: buffers))
    ttnn.deallocate(forward())
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    x = forward()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    programs = mesh_device.num_program_cache_entries()
    for images in ([], [(0, CHUNK)], [(10, 5)], [], []):
        refs = [MediaRef(0, s, s + n, bytes([i + 1]) * 32) for i, (s, n) in enumerate(images)]
        embs = {r.media_key: torch.randn(r.num_tokens, HIDDEN).to(torch.bfloat16) for r in refs}
        rows_of = lambda r: embs[r.media_key].view(torch.int16).numpy()
        buffers.release_tables()
        buffers.refill(plan_media_splice(refs, chunks, rows_of, sp, CHUNK // sp, by_position=not shard_vocab_on_sp))
        tokens = torch.randint(0, VOCAB, (CHUNK,), dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_device(device_tokens(mesh_device, tokens)), tokens_dev)
        want = F.embedding(tokens.long(), table)
        for r in refs:
            want[r.start_pos : r.end_pos] = embs[r.media_key]

        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        got = ttnn.to_torch(
            x, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_shape, dims=(2, 3))
        ).reshape(CHUNK, -1)[:, :HIDDEN]
        assert torch.equal(got, want), f"images {images}"
        assert addresses() == before, "a refill or release_tables moved a buffer the captured splice reads"
    assert mesh_device.num_program_cache_entries() == programs, "a refill or replay compiled a program"
    ttnn.release_trace(mesh_device, trace_id)


@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
def test_warm_media_reaches_packed_forwards(monkeypatch, shard_vocab_on_sp):
    """compile() warms every table height a packed forward can reach: images can fill all its chunks, not just one."""
    monkeypatch.setattr(tt_prefill_runtime.ttnn, "deallocate", lambda t: None)
    sp, chunk, n_chunks = 2, CHUNK, 2
    heights = []
    runtime = runtime_with(None, sp=sp, chunk_size=chunk, mesh_shape=(sp, 1), shard_vocab_on_sp=shard_vocab_on_sp)
    runtime.make_forward_input = lambda tokens, starts: None
    runtime._embed_tokens = lambda inp, media_fn: media_fn()
    runtime._media_splice = lambda chunks, refs, rows_of: heights.append(
        plan_media_splice(refs, chunks, rows_of, sp, chunk // sp, not shard_vocab_on_sp).height
    )
    runtime._media_splice_buffers = SimpleNamespace(release_tables=lambda: None)
    TtPrefillRuntime._warm_media(runtime, chunk, n_chunks)
    assert heights[-1] == table_height(n_chunks * chunk // sp + 1)


class RejectingStore(Store):
    """Raises `error` for any fetch naming `rejected`, as the store does for a key it cannot use (ValueError) or read
    (StoreUnavailable, e.g. a value with several replicas)."""

    def __init__(self, embs: dict, rejected: bytes, error: Exception):
        super().__init__(embs)
        self.rejected, self.error = rejected, error

    def fetch_batch(self, requests) -> list:
        if any(FetchRequest(*r).media_key == self.rejected for r in requests):
            raise self.error
        return super().fetch_batch(requests)


class FlakyStore(Store):
    """Fails its first fetch_batch with Missing, then serves every key: a value briefly not readable."""

    def __init__(self, embs: dict):
        super().__init__(embs)
        self.calls = 0

    def fetch_batch(self, requests) -> list:
        self.calls += 1
        if self.calls == 1:
            raise Missing("briefly not a complete replica")
        return super().fetch_batch(requests)


@pytest.mark.parametrize("bad", ["missing", "wrong_size", "corrupt_value", "rejected_key", "unreadable_key"])
def test_bad_media_fails_only_its_chunk(bad):
    """A packed forward of two slots: the chunk with two images that cannot be served is reported once through the
    failure sink, by its slot and range, and the other slot's image is still spliced."""
    sp, chunk = 2, 128
    good, other = bytes([1]) * 32, bytes([2]) * 32
    embs = {good: torch.randn(40, HIDDEN).to(torch.bfloat16)}
    if bad == "wrong_size":
        embs[other] = torch.randn(10, HIDDEN).to(torch.bfloat16)
    if bad in ("corrupt_value", "rejected_key", "unreadable_key"):  # stored, but unusable or not readable
        embs[other] = torch.randn(20, HIDDEN).to(torch.bfloat16)
    chunks = [PrefillChunk(2, 0, chunk), PrefillChunk(5, 64, 154)]
    refs = [MediaRef(0, 10, 50, good), MediaRef(1, 84, 104, other), MediaRef(1, 120, 140, other)]
    errors = {"rejected_key": ValueError("not valid UTF-8"), "unreadable_key": StoreUnavailable("2 replicas")}
    store = RejectingStore(embs, other, errors[bad]) if bad in errors else Store(embs)
    if bad == "corrupt_value":
        store.values[other] = bytes([7]) + store.values[other][1:]  # an unknown media kind
    runtime = runtime_with(store, sp=sp, chunk_size=chunk, mesh_shape=(sp, 1))
    failed, plans, order = [], [], []
    runtime._chunk_failure_sink = SimpleNamespace(
        chunk_failed=lambda *chunk_range: (failed.append(chunk_range), order.append("failed"))
    )
    runtime._media_splice_buffers = SimpleNamespace(refill=lambda plan: (plans.append(plan), order.append("refill")))

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    assert failed == [(5, 64, 154)]
    assert order == ["refill", "failed"], "the report waits on the ring, so the other images are copied first"
    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    want = plan_media_splice(refs[:1], chunks, u16, sp, chunk // sp)
    assert len(plans) == 1 and torch.equal(plans[0].lookup, want.lookup)


@pytest.mark.parametrize("n_chunks", [1, 2])
def test_a_forward_whose_every_chunk_fails_reports_them_and_splices_nothing(n_chunks):
    """At one chunk per forward, the default, any image that cannot be served fails the whole forward's media; in a
    packed forward every chunk is reported once."""
    chunks = [PrefillChunk(4, 256, 300), PrefillChunk(7, 0, 90)][:n_chunks]
    refs = [MediaRef(0, 260, 280, bytes([3]) * 32), MediaRef(1, 10, 30, bytes([4]) * 32)][:n_chunks]
    runtime = runtime_with(Store({}), sp=2, chunk_size=128, mesh_shape=(2, 1))
    failed = []
    runtime._chunk_failure_sink = SimpleNamespace(chunk_failed=lambda *chunk_range: failed.append(chunk_range))
    runtime._media_splice_buffers = SimpleNamespace(refill=lambda plan: pytest.fail("nothing is left to splice"))

    assert TtPrefillRuntime._media_splice(runtime, chunks, refs) is None
    assert failed == [(4, 256, 300), (7, 0, 90)][:n_chunks]


def test_the_layer_completion_sink_also_takes_chunk_failures():
    runtime, sink = SimpleNamespace(compiled=True), object()
    TtPrefillRuntime.set_layer_completion_sink(runtime, sink)
    assert runtime._chunk_failure_sink is sink


class EvictingStore(Store):
    """Loses `evict` just before its fetch_batch call number `at`, as a store can evict a value between fetches."""

    def __init__(self, embs: dict, evict: bytes, at: int):
        super().__init__(embs)
        self.evict, self.at, self.calls = evict, at, 0

    def fetch_batch(self, requests) -> list:
        self.calls += 1
        if self.calls == self.at:
            del self.values[self.evict]
        return super().fetch_batch(requests)


def test_a_key_lost_on_the_refetch_fails_only_its_chunk():
    """The refetch can miss too, here for a value evicted after it was found: its chunk fails as well, and the forward
    keeps the image that is still there."""
    sp, chunk = 2, 128
    a, b, gone = bytes([1]) * 32, bytes([2]) * 32, bytes([3]) * 32
    embs = {a: torch.randn(30, HIDDEN).to(torch.bfloat16), b: torch.randn(20, HIDDEN).to(torch.bfloat16)}
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(1, 0, chunk), PrefillChunk(2, 0, chunk)]
    refs = [MediaRef(0, 10, 40, a), MediaRef(1, 20, 40, b), MediaRef(2, 5, 25, gone)]
    # Calls: the batch, a check per key (3), then the refetch of a and b, which loses b.
    runtime = runtime_with(EvictingStore(embs, evict=b, at=5), sp=sp, chunk_size=chunk, mesh_shape=(sp, 1))
    failed, plans = [], []
    runtime._chunk_failure_sink = SimpleNamespace(chunk_failed=lambda *chunk_range: failed.append(chunk_range))
    runtime._media_splice_buffers = SimpleNamespace(refill=plans.append)

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    assert sorted(failed) == [(1, 0, chunk), (2, 0, chunk)]
    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    assert torch.equal(plans[0].lookup, plan_media_splice(refs[:1], chunks, u16, sp, chunk // sp).lookup)


def test_a_briefly_unreadable_value_is_retried_once():
    """A batch that misses a key no one-byte fetch can find missing is retried once, and every image is spliced."""
    sp, chunk = 2, 128
    a, b = bytes([1]) * 32, bytes([2]) * 32
    embs = {a: torch.randn(30, HIDDEN).to(torch.bfloat16), b: torch.randn(20, HIDDEN).to(torch.bfloat16)}
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(1, 0, chunk)]
    refs = [MediaRef(0, 10, 40, a), MediaRef(1, 20, 40, b)]
    runtime = runtime_with(FlakyStore(embs), sp=sp, chunk_size=chunk, mesh_shape=(sp, 1))
    failed, plans = [], []
    runtime._chunk_failure_sink = SimpleNamespace(chunk_failed=lambda *chunk_range: failed.append(chunk_range))
    runtime._media_splice_buffers = SimpleNamespace(refill=plans.append)

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    assert failed == []
    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    assert torch.equal(plans[0].lookup, plan_media_splice(refs, chunks, u16, sp, chunk // sp).lookup)


class SizeCappedStore(SharedBufferStore):
    """Fails a fetch_batch of more than `cap` bytes, as the store does when it cannot register a read buffer that
    large."""

    def __init__(self, embs: dict, cap: int):
        super().__init__(embs)
        self.cap, self.batch_sizes = cap, []

    def fetch_batch(self, requests) -> list:
        self.batch_sizes.append(len(requests))
        if sum(len(value) for value in Store.fetch_batch(self, requests)) > self.cap:
            raise StoreUnavailable("registering a read buffer")
        return super().fetch_batch(requests)


def test_a_batch_too_large_to_read_reads_each_image_alone():
    """A batch that fails for its size while every image reads on its own: each is read alone and copied out before
    the next read overwrites the buffer, and no chunk fails."""
    sp, chunk = 2, 128
    a, b = bytes([1]) * 32, bytes([2]) * 32
    embs = {a: torch.randn(30, HIDDEN).to(torch.bfloat16), b: torch.randn(20, HIDDEN).to(torch.bfloat16)}
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(1, 0, chunk)]
    refs = [MediaRef(0, 10, 40, a), MediaRef(1, 20, 40, b)]
    store = SizeCappedStore(embs, cap=len(Store.value(embs[a])))
    runtime = runtime_with(store, sp=sp, chunk_size=chunk, mesh_shape=(sp, 1))
    failed, got = [], []
    runtime._chunk_failure_sink = SimpleNamespace(chunk_failed=lambda *chunk_range: failed.append(chunk_range))
    runtime._media_splice_buffers = SimpleNamespace(
        refill=lambda plan: got.extend(run.rows.copy() for run in plan.runs)
    )

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    assert failed == []
    assert store.batch_sizes == [2, 1, 1, 2, 1, 1], "the batch, a probe per image, the retry, a read per image"
    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    want = [run.rows for run in plan_media_splice(refs, chunks, u16, sp, chunk // sp).runs]
    assert len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))


def test_a_batch_too_large_fails_only_the_image_too_large_alone():
    """When an image cannot be read even alone, only its chunk fails; the image that reads alone is spliced."""
    sp, chunk = 2, 128
    big, small = bytes([1]) * 32, bytes([2]) * 32
    embs = {big: torch.randn(30, HIDDEN).to(torch.bfloat16), small: torch.randn(20, HIDDEN).to(torch.bfloat16)}
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(1, 0, chunk)]
    refs = [MediaRef(0, 10, 40, big), MediaRef(1, 20, 40, small)]
    store = SizeCappedStore(embs, cap=len(Store.value(embs[small])))
    runtime = runtime_with(store, sp=sp, chunk_size=chunk, mesh_shape=(sp, 1))
    failed, got = [], []
    runtime._chunk_failure_sink = SimpleNamespace(chunk_failed=lambda *chunk_range: failed.append(chunk_range))
    runtime._media_splice_buffers = SimpleNamespace(
        refill=lambda plan: got.extend(run.rows.copy() for run in plan.runs)
    )

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    assert failed == [(0, 0, chunk)]
    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    want = [run.rows for run in plan_media_splice(refs[1:], chunks, u16, sp, chunk // sp).runs]
    assert len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))


def test_keys_that_probed_clean_are_not_probed_again():
    """After a probe drops a missing image, a batch of the rest that fails only for its size is retried, then read
    image by image, without probing the rest again."""
    keys = [bytes([i]) * 32 for i in range(1, 4)]
    embs = {k: torch.randn(20, HIDDEN).to(torch.bfloat16) for k in keys[1:]}
    store = SizeCappedStore(embs, cap=media_format.stored_nbytes(20, HIDDEN))
    refs = [MediaRef(i, 10, 30, k) for i, k in enumerate(keys)]

    values, errors = tt_prefill_runtime._fetch_media(store, HIDDEN, refs, isolate=True)

    assert store.batch_sizes == [3, 1, 1, 1, 2, 2, 1, 1], "batch, a probe per key, batch, retry, a read per key"
    assert list(values) == keys[1:] and type(errors[keys[0]]) is Missing


class DownStore(SizeCappedStore):
    """Unreachable from fetch_batch call number `down_at` on, as when the master goes down."""

    def __init__(self, embs: dict, down_at: int, cap: int):
        super().__init__(embs, cap)
        self.down_at, self.fetches = down_at, 0

    def fetch_batch(self, requests) -> list:
        self.fetches += 1
        if self.fetches >= self.down_at:
            raise StoreUnreachable("Mooncake master is unreachable")
        return super().fetch_batch(requests)


@pytest.mark.parametrize(
    "down_at, missing, cap, fetches, errors",
    [
        (1, False, 1 << 40, 2, [StoreUnreachable] * 3),  # the batch and its one retry
        (3, True, 1 << 40, 3, [Missing, StoreUnreachable, StoreUnreachable]),  # the probe after one that missed
        # Too large to read together twice, 3 clean probes, then the second read alone.
        (7, False, media_format.stored_nbytes(20, HIDDEN), 7, [None, StoreUnreachable, StoreUnreachable]),
    ],
    ids=["batch", "probe", "read_alone"],
)
def test_an_unreachable_store_stops_the_fetches(down_at, missing, cap, fetches, errors):
    """Every image not read yet fails as unreachable, with no further fetch; one found missing keeps its error."""
    keys = [bytes([i]) * 32 for i in range(1, 4)]
    embs = {k: torch.randn(20, HIDDEN).to(torch.bfloat16) for k in (keys[1:] if missing else keys)}
    store = DownStore(embs, down_at, cap)
    refs = [MediaRef(i, 10, 30, k) for i, k in enumerate(keys)]

    values, got = tt_prefill_runtime._fetch_media(store, HIDDEN, refs, isolate=True)

    assert store.fetches == fetches
    assert [type(got[k]) if k in got else None for k in keys] == errors
    assert list(values) == [k for k, e in zip(keys, errors) if e is None]


def test_missing_media_refetches_the_rest_in_one_batch():
    """A missing key fails the whole batch, and finding it overwrites the shared buffer: the images that remain are
    fetched again in one batch, so their spliced rows are their own."""
    sp, chunk = 2, 128
    a, b, gone = bytes([1]) * 32, bytes([2]) * 32, bytes([3]) * 32
    embs = {a: torch.randn(30, HIDDEN).to(torch.bfloat16), b: torch.randn(20, HIDDEN).to(torch.bfloat16)}
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(1, 0, chunk), PrefillChunk(2, 0, chunk)]
    refs = [MediaRef(0, 10, 40, a), MediaRef(1, 20, 40, b), MediaRef(2, 5, 25, gone)]
    runtime = runtime_with(SharedBufferStore(embs), sp=sp, chunk_size=chunk, mesh_shape=(sp, 1))
    failed, got = [], []
    runtime._chunk_failure_sink = SimpleNamespace(chunk_failed=lambda *chunk_range: failed.append(chunk_range))
    runtime._media_splice_buffers = SimpleNamespace(
        refill=lambda plan: got.extend(run.rows.copy() for run in plan.runs)
    )

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    assert failed == [(2, 0, chunk)]
    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    want = [run.rows for run in plan_media_splice(refs[:2], chunks, u16, sp, chunk // sp).runs]
    assert len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))


@pytest.mark.parametrize("shard_vocab_on_sp", [True, False], ids=["vocab_sharded_2d", "by_position_1d"])
def test_one_batched_fetch_per_forward(shard_vocab_on_sp):
    """A packed forward naming one image in two chunks reads every value in one fetch, before the next fetch could
    overwrite it."""
    sp, chunk = 2, 128
    a, b = bytes([1]) * 32, bytes([2]) * 32
    embs = {a: torch.randn(100, HIDDEN).to(torch.bfloat16), b: torch.randn(20, HIDDEN).to(torch.bfloat16)}
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(0, chunk, 2 * chunk)]
    refs = [MediaRef(0, 100, 200, a), MediaRef(1, 100, 200, a), MediaRef(1, 220, 240, b)]
    store = SharedBufferStore(embs)
    runtime = runtime_with(store, sp=sp, chunk_size=chunk, mesh_shape=(sp, 1), shard_vocab_on_sp=shard_vocab_on_sp)
    got = []
    runtime._media_splice_buffers = SimpleNamespace(
        refill=lambda plan: got.extend(run.rows.copy() for run in plan.runs)
    )

    TtPrefillRuntime._media_splice(runtime, chunks, refs)

    u16 = lambda r: embs[r.media_key].view(torch.int16).numpy().view(np.uint16)
    want = [run.rows for run in plan_media_splice(refs, chunks, u16, sp, chunk // sp, not shard_vocab_on_sp).runs]
    assert store.calls == 1
    assert len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))


def test_one_batched_fetch_rejects_a_wrong_size_value(expect_error):
    """A stored value whose row count is not its ref's fails the forward, even when only part of the ref is in it."""
    key = bytes([1]) * 32
    runtime = runtime_with(Store({key: torch.randn(30, HIDDEN)}), sp=2, chunk_size=CHUNK, mesh_shape=(2, 1))
    chunks = [PrefillChunk(0, 0, CHUNK)]
    with expect_error(ValueError, "stored value has 30 tokens"):
        TtPrefillRuntime._media_splice(runtime, chunks, [MediaRef(0, CHUNK - 8, CHUNK + 32, key)])


def test_failed_fetch_frees_the_input(monkeypatch, expect_error):
    """A forward whose image value is missing raises, and still frees the token input it consumes."""
    freed = []
    monkeypatch.setattr(tt_prefill_runtime.ttnn, "deallocate", freed.append)
    runtime = TtPrefillRuntime.__new__(TtPrefillRuntime)
    vars(runtime).update(vars(runtime_with(StubEmbeddingReader(HIDDEN), sp=1, chunk_size=CHUNK, mesh_shape=(1, 1))))
    vars(runtime.config).update(forward_chunks=1, num_users=1, max_seq_len=CHUNK, is_first_rank=True)
    runtime.model_built = True
    runtime._embed_tokens = lambda tokens, media_fn: media_fn()
    tokens = object()

    with expect_error(Missing, bytes(32).hex()):
        runtime.prefill_forward(tokens, None, [PrefillChunk(0, 0, CHUNK)], media_refs=[MediaRef(0, 0, 10, bytes(32))])
    assert freed == [tokens]


def one_dense_layer_state(cfg: dict, inter: int) -> dict:
    hidden, hd = cfg["hidden_size"], cfg["head_dim"]
    nq, nkv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    rand, norm = (lambda *s: torch.randn(*s) * 0.02), (lambda n: torch.randn(n) * 0.1)
    p = "model.layers.0."
    state = {
        "model.embed_tokens.weight": rand(VOCAB, hidden),
        "model.norm.weight": norm(hidden),
        "lm_head.weight": rand(VOCAB, hidden),
        p + "input_layernorm.weight": norm(hidden),
        p + "post_attention_layernorm.weight": norm(hidden),
        p + "self_attn.q_proj.weight": rand(nq, hidden),
        p + "self_attn.k_proj.weight": rand(nkv, hidden),
        p + "self_attn.v_proj.weight": rand(nkv, hidden),
        p + "self_attn.o_proj.weight": rand(hidden, nq),
        p + "self_attn.q_norm.weight": norm(hd),
        p + "self_attn.k_norm.weight": norm(hd),
        p + "mlp.gate_proj.weight": rand(inter, hidden),
        p + "mlp.up_proj.weight": rand(inter, hidden),
        p + "mlp.down_proj.weight": rand(hidden, inter),
    }
    return convert_hf_qkv_to_meta_format_partial(state, hd, cfg["rotary_dim"])


@parametrize_mesh_with_fabric(mesh_shapes=[(8, 4)], linear_fabric=True)
@pytest.mark.parametrize("shard_vocab_on_sp", ["1", "0"], ids=["vocab_sharded_2d", "by_position_1d"])
def test_prefill_forward_writes_image_rows_to_kv(mesh_device, device_params, monkeypatch, shard_vocab_on_sp):
    """prefill_chunk with media refs on a one-layer runtime with random weights. Layer 0's K and V at a position
    depend only on that position's embedding, so exactly the image positions' K and V change, and not with the
    tokens under the images."""
    monkeypatch.setenv("M3_EMBED_SHARD_VOCAB", shard_vocab_on_sp)
    sp, chunk = mesh_device.shape[0], 1024
    torch.manual_seed(0)
    cfg = with_layer_schedule(load_config(), [0], [0])
    cfg.update(intermediate_size=512, vocab_size=VOCAB)
    hf_config = SimpleNamespace(**cfg)
    images = [(100, 300, bytes([1]) * 32), (700, 60, bytes([2]) * 32)]
    embs = {key: torch.randn(n, hf_config.hidden_size).to(torch.bfloat16) * 0.02 for _, n, key in images}
    config = TtPrefillRuntimeConfig(
        num_layers=1, max_seq_len=chunk, mesh_shape=tuple(mesh_device.shape), chunk_size=chunk, num_users=3
    )
    runtime = TtPrefillRuntime(mesh_device, hf_config, one_dense_layer_state(cfg, 512), config, Store(embs))
    kv_cache = allocate_kv_caches(
        mesh_device, num_layers=1, max_seq_len=chunk, num_users=3, head_dim=hf_config.head_dim
    )

    tokens = torch.randint(0, VOCAB, (chunk,), dtype=torch.int32)
    is_image = image_mask(images, 0, chunk)
    refs = [MediaRef(0, s, s + n, key) for s, n, key in images]
    for slot, (slot_tokens, slot_refs) in enumerate(
        [(tokens, []), (tokens, refs), (torch.where(is_image, 0, tokens), refs)]
    ):
        inp = runtime.make_chunk_input(slot_tokens.tolist(), 0)
        runtime.prefill_chunk(inp, kv_cache, slot_id=slot, actual_start=0, actual_end=chunk, media_refs=slot_refs)
    ttnn.synchronize_device(mesh_device)

    slots_kv = [runtime.read_slot_kv(kv_cache, slot) for slot in range(3)]
    for i, name in enumerate(("k", "v")):
        text, image, other_tokens = (naturalize_kv_block(kv[i][0], chunk, sp, chunk, chunk) for kv in slots_kv)
        changed = (image != text).any(-1).any(0)
        assert torch.equal(changed, is_image), f"{name}: the positions an image changed are not the image's"
        assert torch.equal(image, other_tokens), f"{name}: the tokens under an image changed its {name}"
    kv_cache.deallocate()
    runtime.release_sub_device_managers()


def tiny_hf_model():
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLConfig
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLModel

    config = MiniMaxM3VLConfig(
        text_config=dict(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            num_local_experts=2,
            num_experts_per_tok=1,
            dense_intermediate_size=64,
            shared_intermediate_size=64,
            rotary_dim=32,
            index_head_dim=32,
            bos_token_id=None,
            eos_token_id=None,
        ),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2),
        projector_hidden_size=64,
        image_token_index=IMAGE_TOKEN,
    )
    return MiniMaxM3VLModel(config).eval().to(torch.bfloat16)


def hf_prompt(layout, model):
    """Expanded token ids, (start, num_tokens, key) per image and the HF image features, for a layout of text
    lengths and (h, w) images."""
    from transformers.models.minimax_m3_vl.image_processing_minimax_m3_vl import MiniMaxM3VLImageProcessor

    processor = MiniMaxM3VLImageProcessor()
    merge = model.config.vision_config.spatial_merge_size
    rng = np.random.default_rng(0)
    ids, images, features = [], [], []
    for part in layout:
        if isinstance(part, int):
            ids += rng.integers(0, IMAGE_TOKEN, part).tolist()
            continue
        image = processor(images=[rng.integers(0, 256, (*part, 3), dtype=np.uint8)], return_tensors="pt")
        n = int(image["image_grid_thw"].prod()) // merge**2
        with torch.no_grad():
            features.append(
                model.get_image_features(
                    pixel_values=image["pixel_values"].to(torch.bfloat16), image_grid_thw=image["image_grid_thw"]
                ).pooler_output
            )
        images.append((len(ids) + 1, n, bytes([len(images) + 1]) * 32))
        ids += [VISION_START] + [IMAGE_TOKEN] * n + [VISION_END]
    return torch.tensor(ids), images, features


@parametrize_mesh_with_fabric(mesh_shapes=[(1, 1), (2, 4), (8, 4)], linear_fabric=True)
@pytest.mark.parametrize(
    "layout,first_chunk_start",
    [
        pytest.param([3, (64, 96), 5, (84, 84), 10, (56, 112), 4], 0, id="several_images"),
        pytest.param([100, (280, 448), 40], 0, id="image_across_chunks"),
        pytest.param([100, (280, 448), 40], 128, id="resume_mid_image"),
    ],
)
def test_post_splice_vs_hf(mesh_device, device_params, monkeypatch, layout, first_chunk_start):
    pytest.importorskip("transformers.models.minimax_m3_vl", reason="needs transformers with minimax_m3_vl")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    torch.manual_seed(0)
    model = tiny_hf_model()
    ids, images, features = hf_prompt(layout, model)

    with torch.no_grad():
        embeds = model.get_input_embeddings()(ids[None])
        all_features = torch.cat(features)
        mask, _ = model.get_placeholder_mask(ids[None], embeds, image_features=all_features)
        want = embeds.masked_scatter(mask, all_features)[0]

    store = Store({key: f for (_, _, key), f in zip(images, features)})
    table = model.get_input_embeddings().weight.detach()
    got = splice_chunks(mesh_device, table, ids.to(torch.int32), images, store, first_chunk_start)

    is_image = image_mask(images, first_chunk_start, len(ids))
    assert torch.equal(is_image, ids[first_chunk_start:] == IMAGE_TOKEN), "image positions differ from HF's"
    check(got, want[first_chunk_start:], images, first_chunk_start, len(ids))
