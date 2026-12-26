# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only contract regression tests for Qwen3VLPrefill.prefill and KV readback.

Exercises last-token exclusion, multi-image splicing, deepstack feature injection,
M-RoPE delta propagation, successive requests on one engine instance, exported KV
ordering, and the final-cache-page aliasing guard in ``_read_cache`` using lightweight
fakes so the suite runs without TT hardware or checkpoint downloads.
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch


def _import_prefill_module():
    """Import models.demos.qwen3_vl.tt.prefill, stubbing ttnn only if unavailable or unbuilt."""
    try:
        import ttnn

        has_ttnn = hasattr(ttnn, "bfloat8_b")
    except ModuleNotFoundError:
        has_ttnn = False
    if not has_ttnn:
        stub = types.ModuleType("ttnn")
        stub.bfloat8_b = "bfloat8_b"
        stub.bfloat16 = "bfloat16"
        stub.TILE_LAYOUT = "TILE_LAYOUT"
        stub.ROW_MAJOR_LAYOUT = "ROW_MAJOR_LAYOUT"
        sys.modules["ttnn"] = stub
    return importlib.import_module("models.demos.qwen3_vl.tt.prefill")


prefill_mod = _import_prefill_module()


def _permute_1d(tensor: torch.Tensor) -> torch.Tensor:
    shape = tensor.shape
    dim = shape[-1]
    assert dim % 2 == 0
    reshaped = tensor.reshape(*shape[:-1], dim // 2, 2)
    return torch.cat((reshaped[..., 0], reshaped[..., 1]), dim=-1)


class _FakeTTTensor:
    """Minimal stand-in for a ttnn.Tensor with explicit buffer identity and shards."""

    _next_addr = 1000

    def __init__(self, data: torch.Tensor, *, addr: int | None = None, shards: list[torch.Tensor] | None = None):
        self.data = data
        self.shape = tuple(data.shape)
        self.dtype = data.dtype
        if addr is None:
            _FakeTTTensor._next_addr += 1
            addr = _FakeTTTensor._next_addr
        self._addr = addr
        self._shards = shards

    def buffer_address(self) -> int:
        return self._addr

    def device_shards(self) -> list[_FakeTTTensor]:
        if self._shards is not None:
            return [_FakeTTTensor(s) for s in self._shards]
        # Split along KV-head dim (dim=1) across 2 simulated devices when 4D.
        if self.data.ndim == 4 and self.data.shape[1] >= 2 and self.data.shape[1] % 2 == 0:
            s0, s1 = torch.chunk(self.data, 2, dim=1)
            return [_FakeTTTensor(s0), _FakeTTTensor(s1)]
        return [_FakeTTTensor(self.data)]


class _FakeTTNN:
    """Minimal ttnn double tracking allocations, slices, and deallocations."""

    bfloat8_b = "bfloat8_b"
    bfloat16 = "bfloat16"
    TILE_LAYOUT = "TILE_LAYOUT"
    ROW_MAJOR_LAYOUT = "ROW_MAJOR_LAYOUT"

    def __init__(self):
        self.deallocated: list[_FakeTTTensor] = []
        self.sync_calls: int = 0

    def ShardTensor2dMesh(self, mesh, dims, mesh_shape):
        return ("ShardTensor2dMesh", dims, mesh_shape)

    def from_torch(self, tensor, device=None, dtype=None, layout=None, mesh_mapper=None):
        return _FakeTTTensor(tensor.clone())

    def to_torch(self, tensor: _FakeTTTensor) -> torch.Tensor:
        return tensor.data.clone()

    def slice(self, tensor: _FakeTTTensor, start: list[int], end: list[int]) -> _FakeTTTensor:
        full_range = start == [0, 0, 0, 0] and end == list(tensor.shape)
        sliced = tensor.data[start[0] : end[0], start[1] : end[1], start[2] : end[2], start[3] : end[3]]
        # Match device behavior: full-range slice aliases the source buffer.
        return _FakeTTTensor(sliced, addr=tensor.buffer_address() if full_range else None)

    def to_layout(self, tensor: _FakeTTTensor, layout) -> _FakeTTTensor:
        return _FakeTTTensor(tensor.data.clone())

    def get_device_tensors(self, tensor: _FakeTTTensor) -> list[_FakeTTTensor]:
        return tensor.device_shards()

    def deallocate(self, tensor: _FakeTTTensor) -> None:
        self.deallocated.append(tensor)

    def synchronize_device(self, mesh) -> None:
        self.sync_calls += 1


class _FakeTTTGenerator:
    def _get_prefill_user_page_table(self, page_table, kv_cache, n):
        return page_table


class _FakeGenerator:
    """Captures prefill_forward_single_user_text calls and populates deterministic KV blocks."""

    def __init__(self, vocab_size: int, kv_cache: list[list[_FakeTTTensor]], block_size: int):
        self._ttt_generator = _FakeTTTGenerator()
        self.vocab_size = vocab_size
        self.kv_cache = kv_cache
        self.block_size = block_size
        self.calls: list[dict] = []

    def prefill_forward_single_user_text(
        self,
        x_tt,
        *,
        page_table,
        user_id,
        last_token_idx,
        rot_mats,
        kv_cache,
        deepstack_visual_embeds=None,
    ):
        call_idx = len(self.calls)
        self.calls.append(
            {
                "x": x_tt.data.clone(),
                "page_table": page_table.clone(),
                "user_id": user_id,
                "last_token_idx": last_token_idx,
                "rot_mats": rot_mats,
                "deepstack_visual_embeds": (
                    [t.data.clone() for t in deepstack_visual_embeds] if deepstack_visual_embeds is not None else None
                ),
                "deepstack_handles": list(deepstack_visual_embeds) if deepstack_visual_embeds is not None else None,
            }
        )
        n = last_token_idx + 1
        # Write deterministic, position-indexed K and V into the paged cache for positions [0, n).
        for layer_idx, (k_cache, v_cache) in enumerate(kv_cache):
            k_cache.data.zero_()
            v_cache.data.zero_()
            _, n_kv_heads, block_size, head_dim = k_cache.data.shape
            for pos in range(n):
                blk = pos // block_size
                off = pos % block_size
                # Encode (call_idx, layer_idx, pos, head, dim) uniquely.
                for h in range(n_kv_heads):
                    base = (call_idx + 1) * 1000.0 + layer_idx * 100.0 + pos * 10.0 + h
                    dims = torch.arange(head_dim, dtype=torch.float32) * 0.01
                    k_cache.data[blk, h, off, :] = (base + dims).to(torch.bfloat16)
                    v_cache.data[blk, h, off, :] = (-base - dims).to(torch.bfloat16)

        logits = torch.arange(self.vocab_size, dtype=torch.float32) + float(last_token_idx) + 0.25 * (call_idx + 1)
        return logits.reshape(1, 1, self.vocab_size)


def _build_engine(
    monkeypatch,
    *,
    max_seq_len: int = 256,
    block_size: int = 32,
    vocab_size: int = 64,
    hidden_size: int = 8,
    n_layers: int = 2,
    n_kv_heads: int = 4,
    head_dim: int = 8,
    image_token_id: int = 50,
    pad_id: int = 0,
    spatial_merge_size: int = 2,
):
    fake_ttnn = _FakeTTNN()
    monkeypatch.setattr(prefill_mod, "ttnn", fake_ttnn)

    # Ensure models.tt_transformers.tt.load_checkpoints.permute_1d is importable even without tt_transformers.
    try:
        importlib.import_module("models.tt_transformers.tt.load_checkpoints")
    except ModuleNotFoundError:
        for mod_name in (
            "models.tt_transformers",
            "models.tt_transformers.tt",
            "models.tt_transformers.tt.load_checkpoints",
        ):
            if mod_name not in sys.modules:
                monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
        monkeypatch.setattr(
            sys.modules["models.tt_transformers.tt.load_checkpoints"], "permute_1d", _permute_1d, raising=False
        )

    # Deterministic host M-RoPE helpers: text-only -> delta 0; images -> negative delta equal to
    # -(n_image_tokens - num_images) to mimic 2D spatial compression.
    def _fake_get_rope_index(hf_config, ids, image_grid_thw=None, attention_mask=None):
        seq_len = len(ids)
        pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, seq_len).clone()
        if image_grid_thw is None:
            return pos, 0
        n_img = int((ids == hf_config.image_token_id).sum())
        delta = -(n_img - int(image_grid_thw.shape[0]))
        return pos, delta

    def _fake_rope_cos_sin(text_config, positions):
        seq_len = positions.shape[1]
        cos = torch.ones(1, 1, seq_len, head_dim, dtype=torch.float32)
        sin = torch.zeros(1, 1, seq_len, head_dim, dtype=torch.float32)
        return cos, sin

    monkeypatch.setattr(prefill_mod, "get_rope_index", _fake_get_rope_index)
    monkeypatch.setattr(prefill_mod, "rope_cos_sin", _fake_rope_cos_sin)

    max_num_blocks = math.ceil(max_seq_len / block_size)
    kv_cache = [
        [
            _FakeTTTensor(torch.zeros(max_num_blocks, n_kv_heads, block_size, head_dim, dtype=torch.bfloat16)),
            _FakeTTTensor(torch.zeros(max_num_blocks, n_kv_heads, block_size, head_dim, dtype=torch.bfloat16)),
        ]
        for _ in range(n_layers)
    ]

    # Distinct per-token embeddings so splicing and padding are directly observable.
    embedding = torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size) / 100.0

    engine = object.__new__(prefill_mod.Qwen3VLPrefill)
    engine.mesh = "fake_mesh"
    engine.max_seq_len = max_seq_len
    engine.block_size = block_size
    engine.vision_precision = "full"
    engine.log = lambda *a, **kw: None
    engine.hf_config = SimpleNamespace(
        image_token_id=image_token_id,
        video_token_id=51,
        vision_config=SimpleNamespace(spatial_merge_size=spatial_merge_size),
        text_config=SimpleNamespace(head_dim=head_dim),
    )
    engine.model_args = SimpleNamespace(cluster_shape=(1, 2))
    engine.n_kv_heads = n_kv_heads
    engine.head_dim = head_dim
    engine.embedding = embedding
    engine.pad_id = pad_id
    engine.kv_cache = kv_cache
    engine.generator = _FakeGenerator(vocab_size, kv_cache, block_size)
    engine.page_table = torch.arange(max_num_blocks, dtype=torch.int32).reshape(1, -1)
    engine._vision = None
    return engine, fake_ttnn


def test_text_only_prefill_and_kv_ordering(monkeypatch):
    engine, fake_ttnn = _build_engine(monkeypatch, max_seq_len=256, block_size=32)
    prompt_ids = [3, 5, 7, 9, 11, 13]  # 6 tokens -> prefill feeds 5 tokens (excludes 13)

    res = engine.prefill(prompt_ids)

    assert res.n == 5
    assert res.rope_delta == 0
    assert res.n_image_tokens == 0
    assert res.vision_info is None
    assert res.logits_last.dtype == torch.float32
    assert res.logits_last.shape == (64,)
    assert torch.allclose(res.logits_last, torch.arange(64, dtype=torch.float32) + 4.25)

    assert len(engine.generator.calls) == 1
    call = engine.generator.calls[0]
    assert call["last_token_idx"] == 4
    assert call["deepstack_visual_embeds"] is None

    # Padded prefill length is at least 128; positions [0, 5) are prompt_ids[:-1], [5, 128) are pad_id.
    x = call["x"]
    assert x.shape == (1, 128, 8)
    expected_prefix = engine.embedding[torch.tensor(prompt_ids[:-1])].to(torch.bfloat16)
    expected_pad = engine.embedding[engine.pad_id].to(torch.bfloat16).expand(128 - 5, -1)
    assert torch.equal(x[0, :5], expected_prefix)
    assert torch.equal(x[0, 5:], expected_pad)
    assert fake_ttnn.sync_calls == 1

    # Exported KV ordering: [layers, n, n_kv_heads, head_dim], bfloat16, K un-permuted, V unpermuted.
    k, v = engine.read_kv(res.n)
    assert k.shape == (2, 5, 4, 8)
    assert v.shape == (2, 5, 4, 8)
    assert k.dtype == torch.bfloat16
    assert v.dtype == torch.bfloat16
    for layer_idx in range(2):
        for pos in range(5):
            for h in range(4):
                base = 1000.0 + layer_idx * 100.0 + pos * 10.0 + h
                raw = (base + torch.arange(8, dtype=torch.float32) * 0.01).to(torch.bfloat16)
                assert torch.equal(k[layer_idx, pos, h], _permute_1d(raw))
                assert torch.equal(v[layer_idx, pos, h], (-raw))


def test_last_token_cannot_be_image_token(monkeypatch, expect_error):
    engine, _ = _build_engine(monkeypatch, image_token_id=50)
    with expect_error(AssertionError, "last prompt token must be text"):
        engine.prefill([1, 2, 50])


def test_multi_image_prefill_splicing_deepstack_and_rope_delta(monkeypatch):
    engine, fake_ttnn = _build_engine(monkeypatch, max_seq_len=256, block_size=32, image_token_id=50, hidden_size=8)

    # Two images: grid [1, 2, 4] -> 2 tokens, grid [1, 4, 4] -> 4 tokens (total 6 image tokens).
    image_grid_thw = torch.tensor([[1, 2, 4], [1, 4, 4]], dtype=torch.long)
    prompt_ids = [1, 50, 50, 2, 50, 50, 50, 50, 3, 4]  # n = 9 (last token 4 excluded)
    image_positions = [1, 2, 4, 5, 6, 7]

    fake_embeds = torch.arange(6 * 8, dtype=torch.float32).reshape(6, 8) + 10.0
    fake_deepstack = [
        torch.full((6, 8), 1.5, dtype=torch.float32),
        torch.full((6, 8), 2.5, dtype=torch.float32),
        torch.full((6, 8), 3.5, dtype=torch.float32),
    ]
    encode_calls = []

    def _fake_encode_images(pixel_values, grid):
        encode_calls.append((pixel_values, grid.clone()))
        return fake_embeds, fake_deepstack

    monkeypatch.setattr(engine, "encode_images", _fake_encode_images)

    res = engine.prefill(prompt_ids, pixel_values="dummy_pixels", image_grid_thw=image_grid_thw)

    assert res.n == 9
    assert res.n_image_tokens == 6
    assert res.rope_delta == -4  # -(6 image tokens - 2 images)
    assert res.vision_info is not None
    assert res.vision_info["grids"] == [[1, 2, 4], [1, 4, 4]]
    assert len(encode_calls) == 1
    assert encode_calls[0][0] == "dummy_pixels"

    call = engine.generator.calls[0]
    x = call["x"]
    assert x.shape == (1, 128, 8)
    # Image rows contain spliced image embeddings; text rows keep token embeddings.
    assert torch.equal(x[0, image_positions], fake_embeds.to(torch.bfloat16))
    for pos in (0, 3, 8):
        assert torch.equal(x[0, pos], engine.embedding[prompt_ids[pos]].to(torch.bfloat16))

    # Deepstack features: 3 tensors of [P, H], non-zero only at image rows.
    ds = call["deepstack_visual_embeds"]
    assert ds is not None and len(ds) == 3
    non_image_positions = [i for i in range(128) if i not in image_positions]
    for feat, expected_val in zip(ds, (1.5, 2.5, 3.5)):
        assert feat.shape == (128, 8)
        assert torch.equal(feat[image_positions], torch.full((6, 8), expected_val, dtype=torch.bfloat16))
        assert torch.equal(feat[non_image_positions], torch.zeros(len(non_image_positions), 8, dtype=torch.bfloat16))

    # All deepstack device tensors must be deallocated after sync.
    for handle in call["deepstack_handles"]:
        assert handle in fake_ttnn.deallocated


def test_successive_requests_have_no_state_bleed(monkeypatch):
    engine, _ = _build_engine(monkeypatch, max_seq_len=256, block_size=32, image_token_id=50, hidden_size=8)

    # Request 1: multi-image
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long)  # 1 + 1 = 2 image tokens
    embeds = torch.ones(2, 8, dtype=torch.float32) * 5.0
    deepstack = [torch.ones(2, 8, dtype=torch.float32) * (i + 1) for i in range(3)]
    res1 = engine.prefill([1, 50, 2, 50, 3, 4], image_grid_thw=grid, image_embeds=(embeds, deepstack))
    k1, _ = engine.read_kv(res1.n)

    # Request 2: text-only on the same engine instance
    res2 = engine.prefill([10, 11, 12, 13])
    k2, _ = engine.read_kv(res2.n)

    assert res1.n == 5 and res1.n_image_tokens == 2 and res1.rope_delta == 0
    assert res2.n == 3 and res2.n_image_tokens == 0 and res2.rope_delta == 0
    assert res2.vision_info is None

    # Second call must not carry over deepstack features from the first call.
    assert engine.generator.calls[0]["deepstack_visual_embeds"] is not None
    assert engine.generator.calls[1]["deepstack_visual_embeds"] is None
    assert not torch.equal(k1[:, :3], k2)


@pytest.mark.parametrize(
    ("n_blocks", "expect_part_deallocated"),
    [
        (4, False),  # Final cache page boundary: full-range slice aliases persistent cache
        (2, True),  # Partial slice: distinct buffer must be deallocated
    ],
    ids=["final_page_aliased", "partial_slice_freed"],
)
def test_read_cache_final_page_aliasing_guard(monkeypatch, n_blocks, expect_part_deallocated):
    engine, fake_ttnn = _build_engine(monkeypatch, max_seq_len=128, block_size=32)  # 4 blocks total
    cache_tensor = engine.kv_cache[0][0]
    cache_tensor.data.copy_(torch.arange(cache_tensor.data.numel(), dtype=torch.bfloat16).reshape(cache_tensor.shape))

    sliced_handles = []
    orig_slice = fake_ttnn.slice

    def _recording_slice(t, start, end):
        out = orig_slice(t, start, end)
        sliced_handles.append(out)
        return out

    monkeypatch.setattr(fake_ttnn, "slice", _recording_slice)

    out = engine._read_cache(cache_tensor, n_blocks)

    assert out.shape == (n_blocks, engine.n_kv_heads, engine.block_size, engine.head_dim)
    assert torch.equal(out, cache_tensor.data[:n_blocks])
    assert len(sliced_handles) == 1
    part = sliced_handles[0]
    assert (part.buffer_address() == cache_tensor.buffer_address()) is (not expect_part_deallocated)
    assert (part in fake_ttnn.deallocated) is expect_part_deallocated
    # The untilized row-major intermediate tensor is always deallocated.
    assert len(fake_ttnn.deallocated) == (2 if expect_part_deallocated else 1)
