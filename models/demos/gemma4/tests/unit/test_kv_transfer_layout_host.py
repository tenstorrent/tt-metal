# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for Gemma4ForCausalLM P/D KV transfer, sliding retention,
vision restart alignment, pair-shard page-size validation, and LCM resume alignment.
"""

import math
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.gemma4.tt.kv_pair_shard import KV_PAIR_SHARD_ENV
from models.ttt_compat.tt.generator import Generator

pytest.importorskip("vllm")

from models.demos.gemma4.tt.generator_vllm import (  # noqa: E402
    Gemma4ForCausalLM,
    Gemma4UnifiedVisionForConditionalGeneration,
    Gemma4VisionForConditionalGeneration,
    gemma4_mm_items_to_restore,
    gemma4_mm_restart_outside_vision_items,
)


class _FakeDevice:
    def __init__(self, num_devices: int):
        self._num_devices = num_devices

    def get_num_devices(self) -> int:
        return self._num_devices


class _FakeTensor:
    def __init__(self, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, chips: int = 4):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.layout = layout
        self._device = _FakeDevice(chips)

    def device(self):
        return self._device


def _make_adapter(
    *,
    bounded_sliding: bool = False,
    lanes: bool = False,
    kv_shared_map: dict[int, int] | None = None,
) -> Gemma4ForCausalLM:
    adapter = object.__new__(Gemma4ForCausalLM)
    adapter.data_parallel = 1
    adapter._bounded_sliding_kv_cache = bounded_sliding
    adapter._lanes_enabled = lambda: lanes
    adapter.model = [SimpleNamespace(kv_shared_layer_map=kv_shared_map or {})]
    return adapter


def _kv_config(num_blocks: int, groups: list[list[str]]):
    return SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[SimpleNamespace(layer_names=names) for names in groups],
    )


def _gemma4_31b_vllm_config(block_size: int):
    layer_types = ["sliding_attention"] * 5 + ["full_attention"]
    text_config = SimpleNamespace(
        layer_types=layer_types,
        num_key_value_heads=16,
        head_dim=256,
        num_global_key_value_heads=4,
        global_head_dim=512,
        sliding_window=1024,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(text_config=text_config), dtype=torch.bfloat16),
        cache_config=SimpleNamespace(block_size=block_size, cache_dtype="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
    )


def test_uniform_mode_26b_a4b_tp4_replicated_global_heads():
    """26B-A4B on TP=4 (HYBRID=0): sliding has 2 heads/chip x 256, global has 1 replicated head/chip x 512."""
    adapter = _make_adapter()
    num_blocks = 16
    per_layer = [
        [
            _FakeTensor((num_blocks, 2, 64, 256), ttnn.bfloat16, chips=4),
            _FakeTensor((num_blocks, 2, 64, 256), ttnn.bfloat16, chips=4),
        ],
        [
            _FakeTensor((num_blocks, 1, 64, 512), ttnn.bfloat16, chips=4),
            _FakeTensor((num_blocks, 1, 64, 512), ttnn.bfloat16, chips=4),
        ],
    ]
    names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    layout = adapter.get_kv_transfer_layout([per_layer], _kv_config(num_blocks, [names]))

    expected_shards = ((0,), (1,), (2,), (3,))
    # 2 heads * (64/32) * (256/32) * 2048 B = 32 tiles * 2048 = 65536 B
    assert [(b, s) for _, b, s in layout[names[0]]] == [(65536, expected_shards), (65536, expected_shards)]
    # 1 head * (64/32) * (512/32) * 2048 B = 32 tiles * 2048 = 65536 B
    assert [(b, s) for _, b, s in layout[names[1]]] == [(65536, expected_shards), (65536, expected_shards)]


def test_hma_shared_buffer_31b_tp4_bfp8():
    """31B on TP=4 (HYBRID=1, bfloat8_b): sliding (bs=64) and full (bs=128) share one (N, 4, 64, 256) tensor."""
    adapter = _make_adapter()
    num_blocks = 32
    shared_k = _FakeTensor((num_blocks, 4, 64, 256), ttnn.bfloat8_b, chips=4)
    shared_v = _FakeTensor((num_blocks, 4, 64, 256), ttnn.bfloat8_b, chips=4)
    per_layer = [None] * 6
    per_layer[0] = [shared_k, shared_v]
    per_layer[5] = [shared_k, shared_v]
    cfg = _kv_config(num_blocks, [["model.layers.0.self_attn"], ["model.layers.5.self_attn"]])

    layout = adapter.get_kv_transfer_layout([per_layer], cfg)

    # 4 heads * (64/32) * (256/32) * 1088 B = 64 tiles * 1088 = 69632 B
    expected_shards = ((0,), (1,), (2,), (3,))
    for name in ("model.layers.0.self_attn", "model.layers.5.self_attn"):
        assert layout[name] == (
            (shared_k, 69632, expected_shards),
            (shared_v, 69632, expected_shards),
        )


def test_pair_shard_31b_tp8_one_to_one_chip_shards(monkeypatch):
    """31B on TP=8 with GEMMA4_KV_PAIR_SHARD=1 emits 8 single-chip shards matching each chip's half-block."""
    monkeypatch.setenv(KV_PAIR_SHARD_ENV, "1")
    adapter = _make_adapter()
    num_blocks = 24
    shared_k = _FakeTensor((num_blocks, 2, 64, 256), ttnn.bfloat8_b, chips=8)
    shared_v = _FakeTensor((num_blocks, 2, 64, 256), ttnn.bfloat8_b, chips=8)
    per_layer = [[shared_k, shared_v]]
    cfg = _kv_config(num_blocks, [["model.layers.0.self_attn"]])

    layout = adapter.get_kv_transfer_layout([per_layer], cfg)

    expected_shards = tuple((c,) for c in range(8))
    # 2 * 2 * 8 * 1088 = 34816 B
    assert layout["model.layers.0.self_attn"] == (
        (shared_k, 34816, expected_shards),
        (shared_v, 34816, expected_shards),
    )

    bad_k = _FakeTensor((num_blocks, 2, 256, 256), ttnn.bfloat8_b, chips=8)
    bad_v = _FakeTensor((num_blocks, 2, 256, 256), ttnn.bfloat8_b, chips=8)
    with pytest.raises(ValueError, match="SDPA_CHUNK_ALIGN"):  # allow-pytest.raises: host test
        adapter.get_kv_transfer_layout([[[bad_k, bad_v]]], cfg)


def test_pair_shard_get_kv_cache_spec_validates_page_size(monkeypatch):
    """GEMMA4_KV_PAIR_SHARD=1 accepts page sizes 64 and 128 and rejects 256."""
    monkeypatch.setenv(KV_PAIR_SHARD_ENV, "1")
    monkeypatch.setattr(Gemma4ForCausalLM, "_HYBRID_KV_CACHE_GROUPS_ENABLED", True)
    monkeypatch.setattr(ttnn, "get_num_devices", lambda: 8, raising=False)

    for ok_bs in (64, 128):
        specs = Gemma4ForCausalLM.get_kv_cache_spec(_gemma4_31b_vllm_config(ok_bs))
        assert specs["model.layers.5.self_attn"].head_size == 256

    with pytest.raises(ValueError, match="SDPA_CHUNK_ALIGN"):  # allow-pytest.raises: host test
        Gemma4ForCausalLM.get_kv_cache_spec(_gemma4_31b_vllm_config(256))


@pytest.mark.parametrize(
    ("prompt_tokens", "block_size", "expected_sliding_bs", "expected_full_bs", "expected_restart"),
    [
        (1472, 128, 128, 256, 1280),
        (1250, 64, 64, 128, 1152),
        (1190, 64, 64, 128, 1152),
    ],
)
def test_hma_sliding_window_retains_full_window_for_d_restart(
    monkeypatch, prompt_tokens, block_size, expected_sliding_bs, expected_full_bs, expected_restart
):
    """SlidingWindowSpec retains the full 1024-token model window for D's earliest recomputed query."""
    monkeypatch.delenv(KV_PAIR_SHARD_ENV, raising=False)
    monkeypatch.setattr(Gemma4ForCausalLM, "_HYBRID_KV_CACHE_GROUPS_ENABLED", True)
    monkeypatch.setattr(
        Gemma4ForCausalLM,
        "model_capabilities",
        {**Gemma4ForCausalLM.model_capabilities, "supports_prefix_caching": True},
    )
    monkeypatch.setattr(ttnn, "get_num_devices", lambda: 4, raising=False)

    specs = Gemma4ForCausalLM.get_kv_cache_spec(_gemma4_31b_vllm_config(block_size))
    sliding_spec = specs["model.layers.0.self_attn"]
    model_window = 1024
    resume_align = math.lcm(128, expected_sliding_bs, expected_full_bs)
    assert sliding_spec.sliding_window == model_window + resume_align

    # Upstream SlidingWindowManager skips max(0, num_computed - spec.sliding_window + 1)
    # and nulls skipped // sliding_bs leading blocks.
    skipped = max(0, prompt_tokens - sliding_spec.sliding_window + 1)
    first_allocated_key = (skipped // expected_sliding_bs) * expected_sliding_bs

    # Upstream NixlBaseConnectorScheduler transfers the last cdiv(spec.sliding_window, bs) + 1 blocks.
    total_blocks = math.ceil(prompt_tokens / expected_sliding_bs)
    blocks_per_sw = math.ceil(sliding_spec.sliding_window / expected_sliding_bs) + 1
    first_transferred_key = max(0, total_blocks - blocks_per_sw) * expected_sliding_bs

    restart = ((prompt_tokens - 1) // resume_align) * resume_align
    assert restart == expected_restart
    first_required_key = max(0, restart - model_window + 1)
    assert first_allocated_key <= first_required_key
    assert first_transferred_key <= first_required_key


def test_hma_sliding_window_unbounded_without_prefix_caching_vs_bounded(monkeypatch):
    """Unbounded HMA retains rewind headroom even with prefix caching off; bounded ring mode keeps base 1024."""
    monkeypatch.delenv(KV_PAIR_SHARD_ENV, raising=False)
    monkeypatch.setattr(Gemma4ForCausalLM, "_HYBRID_KV_CACHE_GROUPS_ENABLED", True)
    monkeypatch.setattr(
        Gemma4ForCausalLM,
        "model_capabilities",
        {**Gemma4ForCausalLM.model_capabilities, "supports_prefix_caching": False},
    )
    monkeypatch.setattr(ttnn, "get_num_devices", lambda: 4, raising=False)

    monkeypatch.setenv("GEMMA4_BOUNDED_SLIDING_KV_CACHE", "0")
    specs_unbounded = Gemma4ForCausalLM.get_kv_cache_spec(_gemma4_31b_vllm_config(128))
    assert specs_unbounded["model.layers.0.self_attn"].sliding_window == 1280

    monkeypatch.setenv("GEMMA4_BOUNDED_SLIDING_KV_CACHE", "1")
    specs_bounded = Gemma4ForCausalLM.get_kv_cache_spec(_gemma4_31b_vllm_config(128))
    assert specs_bounded["model.layers.0.self_attn"].sliding_window == 1024

    # Under HMA + prefix caching OFF, the HMA bounded default overrides the legacy GEMMA4_BOUNDED_SLIDING alias
    # (matching _resolve_vllm_bounded_sliding), so spec_sliding_window stays unextended at 1024.
    monkeypatch.delenv("GEMMA4_BOUNDED_SLIDING_KV_CACHE", raising=False)
    monkeypatch.setenv("GEMMA4_BOUNDED_SLIDING", "0")
    specs_legacy_alias = Gemma4ForCausalLM.get_kv_cache_spec(_gemma4_31b_vllm_config(128))
    assert specs_legacy_alias["model.layers.0.self_attn"].sliding_window == 1024


def test_e2b_kv_shared_sink_layers_declare_empty_parts():
    """E2B/E4B sink layers in kv_shared_layer_map return () so only source layers transfer KV."""
    adapter = _make_adapter(kv_shared_map={2: 0, 3: 1})
    num_blocks = 8
    k0 = _FakeTensor((num_blocks, 1, 128, 256), ttnn.bfloat16, chips=1)
    v0 = _FakeTensor((num_blocks, 1, 128, 256), ttnn.bfloat16, chips=1)
    k1 = _FakeTensor((num_blocks, 1, 64, 512), ttnn.bfloat16, chips=1)
    v1 = _FakeTensor((num_blocks, 1, 64, 512), ttnn.bfloat16, chips=1)
    per_layer = [[k0, v0], [k1, v1], [k0, v0], [k1, v1]]
    names = [f"model.layers.{i}.self_attn" for i in range(4)]

    layout = adapter.get_kv_transfer_layout([per_layer], _kv_config(num_blocks, [names]))

    assert layout[names[0]] == ((k0, 65536, ((0,),)), (v0, 65536, ((0,),)))
    assert layout[names[1]] == ((k1, 65536, ((0,),)), (v1, 65536, ((0,),)))
    assert layout[names[2]] == ()
    assert layout[names[3]] == ()


def test_vision_restart_handles_wrapped_boi_and_lcm_alignment():
    """Wrapped Gemma 4 images ([BOI=255999, IMG=258880, ..., EOI=258881]) rewind cleanly under 128 and 256 alignment."""
    boi, img, eoi = 255999, 258880, 258881
    prompt = torch.full((1, 400), 42, dtype=torch.long)
    prompt[0, 31] = boi
    prompt[0, 32:288] = img
    prompt[0, 288] = eoi

    # 400-token HMA case (align=256): restart 399 -> 256 cuts [31, 289) -> must rewind to 0 and mark user 0 to restore.
    aligned_256 = [(399 // 256) * 256]
    restarted_256 = gemma4_mm_restart_outside_vision_items(aligned_256, prompt, [[31]], [[258]], [img], align=256)
    assert restarted_256 == [0]
    assert gemma4_mm_items_to_restore(restarted_256, [400], [[31]], [[258]]) == [0]

    # 340-token uniform case (align=128): restart 339 -> 256 cuts [31, 289) -> must rewind to 0.
    aligned_128 = [(339 // 128) * 128]
    restarted_128 = gemma4_mm_restart_outside_vision_items(aligned_128, prompt, [[31]], [[258]], [img], align=128)
    assert restarted_128 == [0]
    assert gemma4_mm_items_to_restore(restarted_128, [340], [[31]], [[258]]) == [0]


def test_refuses_vision_pd_bounded_sliding_lanes_and_multi_dp():
    cfg = _kv_config(8, [["model.layers.0.self_attn"]])
    k = _FakeTensor((8, 1, 64, 256), chips=1)
    v = _FakeTensor((8, 1, 64, 256), chips=1)

    for vision_cls in (Gemma4VisionForConditionalGeneration, Gemma4UnifiedVisionForConditionalGeneration):
        vis = object.__new__(vision_cls)
        vis.data_parallel = 1
        with pytest.raises(ValueError, match="P/D KV transfer"):  # allow-pytest.raises: host test
            vis.get_kv_transfer_layout([[[k, v]]], cfg)

    with pytest.raises(ValueError, match="BOUNDED_SLIDING"):  # allow-pytest.raises: host test
        _make_adapter(bounded_sliding=True).get_kv_transfer_layout([[[k, v]]], cfg)

    with pytest.raises(ValueError, match="lane-sharded KV"):  # allow-pytest.raises: standalone --noconftest host test
        _make_adapter(lanes=True).get_kv_transfer_layout([[[k, v]]], cfg)

    with pytest.raises(ValueError, match="single DP submesh"):  # allow-pytest.raises: standalone --noconftest host test
        _make_adapter().get_kv_transfer_layout([[[k, v]], [[k, v]]], cfg)


def test_align_resume_offsets_uses_lcm_of_all_layer_block_sizes(monkeypatch):
    """When HMA or pair-shard gives layers [128, 256], resume offsets floor to 256 rather than 128."""
    adapter = _make_adapter()
    adapter._prefill_page_table_block_sizes = lambda kv_cache: [128, 256]

    # Simulate base Generator._align_resume_offsets returning offsets floored only to min(sizes)=128.
    monkeypatch.setattr(
        Generator,
        "_align_resume_offsets",
        lambda self, num_cached, prompt_lens, kv_cache: [0, 128, 256, 384, 512],
    )

    result = adapter._align_resume_offsets([0, 200, 300, 450, 600], [500, 500, 500, 500, 700], [["kv"]])
    assert result == [0, 0, 256, 256, 512]


def test_modality_soft_tokens_restores_wrapped_boi_image_span():
    """_g4_modality_soft_tokens matches wrapped Gemma 4 vision spans ([BOI, IMG..., EOI]) when payload is stripped."""
    boi, img, eoi, audio = 255999, 258880, 256000, 258881
    prompt = torch.full((400,), 42, dtype=torch.long)
    prompt[31] = boi
    prompt[32:288] = img
    prompt[288] = eoi

    adapter = _make_adapter()
    cached_soft = torch.ones((256, 8), dtype=torch.bfloat16)
    hit_identity = (torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32), 128)
    miss_identity = (torch.tensor([9, 10, 11, 12, 13], dtype=torch.int32), 128)
    hit_key = adapter._g4_mm_item_key(img, 31, 258, hit_identity)
    assert hit_key is not None
    adapter._g4_mm_remember(hit_key, cached_soft)

    # 1. Payload stripped (prefix hit), wrapped span crosses aligned_start=0 -> restores cached soft tokens.
    restored = adapter._g4_modality_soft_tokens(
        user=0,
        prompt=prompt,
        token_id=img,
        payloads=[None],
        companions=[None],
        offsets=[31],
        lengths=[258],
        window_end=400,
        aligned_start=0,
        computed=300,
        identity=hit_identity,
        encode=lambda *_a: (_ for _ in ()).throw(AssertionError("should restore from cache, not encode")),
        companion_required=False,
    )
    assert restored is not None and torch.equal(restored, cached_soft)

    # 2. Same wrapped span with missing cache entry -> raises ValueError instead of silently skipping.
    with pytest.raises(ValueError, match="not in this process's cache"):  # allow-pytest.raises: host test
        adapter._g4_modality_soft_tokens(
            user=0,
            prompt=prompt,
            token_id=img,
            payloads=[None],
            companions=[None],
            offsets=[31],
            lengths=[258],
            window_end=400,
            aligned_start=0,
            computed=300,
            identity=miss_identity,
            encode=lambda *_a: cached_soft,
            companion_required=False,
        )

    # 3. Different modality (audio) querying the same wrapped image span -> skipped cleanly (returns None).
    skipped = adapter._g4_modality_soft_tokens(
        user=0,
        prompt=prompt,
        token_id=audio,
        payloads=[None],
        companions=[None],
        offsets=[31],
        lengths=[258],
        window_end=400,
        aligned_start=0,
        computed=300,
        identity=miss_identity,
        encode=lambda *_a: cached_soft,
        companion_required=False,
    )
    assert skipped is None


def test_assert_spec_resume_alignment_catches_runtime_exceeding_spec(monkeypatch):
    """_assert_spec_resume_alignment fails loudly if runtime block sizes yield a larger LCM than get_kv_cache_spec."""
    monkeypatch.setenv("GEMMA4_KV_PAIR_SHARD", "0")
    adapter = _make_adapter(bounded_sliding=False)
    monkeypatch.setattr(
        Gemma4ForCausalLM,
        "_spec_resume_align_by_key",
        {(Gemma4ForCausalLM.__name__, 128, False): 128},
        raising=False,
    )
    per_layer_specs = [((8, 1, 128, 256), ttnn.bfloat16)]

    # Matching runtime alignment (128 <= 128) passes.
    adapter._prefill_page_table_block_sizes = lambda kv_cache: [128, 128]
    adapter._assert_spec_resume_alignment([["kv"]], per_layer_specs)

    # Runtime alignment exceeding spec headroom (256 > 128) raises AssertionError.
    adapter._prefill_page_table_block_sizes = lambda kv_cache: [128, 256]
    with pytest.raises(AssertionError, match="exceeds the headroom"):  # allow-pytest.raises: host test
        adapter._assert_spec_resume_alignment([["kv"]], per_layer_specs)
