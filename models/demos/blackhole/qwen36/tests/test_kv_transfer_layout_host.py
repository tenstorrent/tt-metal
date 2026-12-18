# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for Qwen36ForCausalLM P/D KV transfer layout and 1-token tail prefill.

No Tenstorrent hardware is required; ttnn tensors and mesh devices are lightweight fakes.
"""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

import ttnn
from models.demos.blackhole.qwen36.tt.kv_cache_spec import FP32_PAGE_BYTES, GdnDims, plan_gdn_block_layout
from models.demos.blackhole.qwen36.tt.qwen36_vllm import Qwen36ForCausalLM, Qwen36MTPContractForCausalLM

_DIMS_TP4 = GdnDims(nk=4, nv=12, dk=128, dv=128, kconv=4)
_DIMS_TP8 = GdnDims(nk=2, nv=6, dk=128, dv=128, kconv=4)
_KV_HEADS_LOCAL = 1
_HEAD_DIM = 256


class _FakeDevice:
    def __init__(self, num_devices: int):
        self._num_devices = num_devices

    def get_num_devices(self) -> int:
        return self._num_devices


class _FakeKVTensor:
    def __init__(self, shape, dtype, num_devices: int, layout=ttnn.TILE_LAYOUT):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.layout = layout
        self._device = _FakeDevice(num_devices)

    def device(self):
        return self._device


def _make_hybrid_layout_fixture(
    *,
    tp: int,
    block_size: int,
    dtype,
    num_blocks: int = 32,
    wrap_submesh: bool = False,
):
    """Build a minimal 8-layer Qwen36-like hybrid (layers 3, 7 full attention; 0,1,2 -> slot 0, 4,5,6 -> slot 1)."""
    dims = _DIMS_TP4 if tp == 4 else _DIMS_TP8
    gdn_layout = plan_gdn_block_layout(
        block_size=block_size,
        kv_heads=_KV_HEADS_LOCAL,
        head_dim=_HEAD_DIM,
        kv_bf8=(dtype == ttnn.bfloat8_b),
        dims=dims,
    )

    attn_indices = [3, 7]
    gdn_slot_map = {0: 0, 1: 0, 2: 0, 4: 1, 5: 1, 6: 1}

    kv_caches = [
        [
            _FakeKVTensor((num_blocks, _KV_HEADS_LOCAL, block_size, _HEAD_DIM), dtype, tp),
            _FakeKVTensor((num_blocks, _KV_HEADS_LOCAL, block_size, _HEAD_DIM), dtype, tp),
        ]
        for _ in attn_indices
    ]
    if wrap_submesh:
        kv_caches = [kv_caches]

    kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.3.self_attn", "model.layers.7.self_attn"]),
            SimpleNamespace(layer_names=["model.layers.0.linear_attn", "model.layers.4.linear_attn"]),
            SimpleNamespace(layer_names=["model.layers.1.linear_attn", "model.layers.5.linear_attn"]),
            SimpleNamespace(layer_names=["model.layers.2.linear_attn", "model.layers.6.linear_attn"]),
        ],
    )

    wrapper = Qwen36ForCausalLM.__new__(Qwen36ForCausalLM)
    wrapper.data_parallel = 1
    wrapper.model = [
        SimpleNamespace(
            _attention_layer_indices=attn_indices,
            gdn_blocks=SimpleNamespace(layout=gdn_layout, layer_slot=gdn_slot_map),
        )
    ]
    return wrapper, kv_caches, kv_cache_config, gdn_layout


@pytest.mark.parametrize(
    ("tp", "block_size", "dtype", "expected_block_bytes"),
    [
        (4, 1024, ttnn.bfloat16, 1 * (1024 // 32) * (256 // 32) * 2048),
        (4, 2048, ttnn.bfloat8_b, 1 * (2048 // 32) * (256 // 32) * 1088),
        (8, 512, ttnn.bfloat16, 1 * (512 // 32) * (256 // 32) * 2048),
        (8, 2048, ttnn.bfloat8_b, 1 * (2048 // 32) * (256 // 32) * 1088),
    ],
)
def test_get_kv_transfer_layout_maps_full_attention_and_gdn_slots(tp, block_size, dtype, expected_block_bytes):
    wrapper, kv_caches, kv_cache_config, gdn_layout = _make_hybrid_layout_fixture(
        tp=tp, block_size=block_size, dtype=dtype
    )
    assert gdn_layout.fp32_slices_are_blocks is True

    layout = wrapper.get_kv_transfer_layout(kv_caches, kv_cache_config)
    assert wrapper._kv_transfer_dram_exported is True

    expected_shards = tuple((c,) for c in range(tp))
    assert set(layout) == {
        "model.layers.0.linear_attn",
        "model.layers.1.linear_attn",
        "model.layers.2.linear_attn",
        "model.layers.3.self_attn",
        "model.layers.4.linear_attn",
        "model.layers.5.linear_attn",
        "model.layers.6.linear_attn",
        "model.layers.7.self_attn",
    }
    for name in (
        "model.layers.0.linear_attn",
        "model.layers.1.linear_attn",
        "model.layers.2.linear_attn",
        "model.layers.3.self_attn",
    ):
        parts = layout[name]
        assert len(parts) == 2
        assert parts[0] == (kv_caches[0][0], expected_block_bytes, expected_shards)
        assert parts[1] == (kv_caches[0][1], expected_block_bytes, expected_shards)
    for name in (
        "model.layers.4.linear_attn",
        "model.layers.5.linear_attn",
        "model.layers.6.linear_attn",
        "model.layers.7.self_attn",
    ):
        parts = layout[name]
        assert len(parts) == 2
        assert parts[0] == (kv_caches[1][0], expected_block_bytes, expected_shards)
        assert parts[1] == (kv_caches[1][1], expected_block_bytes, expected_shards)


def test_get_kv_transfer_layout_accepts_single_submesh_wrapper_and_refuses_multi_dp():
    wrapper, kv_caches, kv_cache_config, _ = _make_hybrid_layout_fixture(
        tp=4, block_size=1024, dtype=ttnn.bfloat16, wrap_submesh=True
    )
    layout = wrapper.get_kv_transfer_layout(kv_caches, kv_cache_config)
    assert layout["model.layers.3.self_attn"][0][0] is kv_caches[0][0][0]

    with pytest.raises(ValueError, match="single DP submesh"):  # allow-pytest.raises: host test
        wrapper.get_kv_transfer_layout([kv_caches[0], kv_caches[0]], kv_cache_config)


def test_get_kv_transfer_layout_refuses_period_2_bf8_tp8_block_1024():
    wrapper, kv_caches, kv_cache_config, gdn_layout = _make_hybrid_layout_fixture(
        tp=8, block_size=1024, dtype=ttnn.bfloat8_b
    )
    assert gdn_layout.fp32_slices_are_blocks is False

    with pytest.raises(ValueError, match="block-ID-independent"):  # allow-pytest.raises: host test
        wrapper.get_kv_transfer_layout(kv_caches, kv_cache_config)


def test_mtp_wrapper_refuses_kv_transfer_layout():
    wrapper, kv_caches, kv_cache_config, _ = _make_hybrid_layout_fixture(tp=4, block_size=1024, dtype=ttnn.bfloat16)
    mtp = Qwen36MTPContractForCausalLM.__new__(Qwen36MTPContractForCausalLM)
    mtp.data_parallel = 1
    mtp.model = wrapper.model

    with pytest.raises(ValueError, match="does not support P/D KV transfer"):  # allow-pytest.raises: host test
        mtp.get_kv_transfer_layout(kv_caches, kv_cache_config)


class _FakeGdnBlocks:
    def __init__(self, block_size=1024, timeline=None):
        self.layout = SimpleNamespace(block_size=block_size)
        self.restored = []
        self.written = []
        self.held = False
        self.released = False
        self._timeline = timeline

    def hold_replaced_tables(self, hold):
        self.held = hold

    def release_held_tables(self):
        self.released = True

    def restore(self, mamba_state, start_blocks):
        self.restored.append(tuple(start_blocks))
        if self._timeline is not None:
            self._timeline.append(("restore", tuple(start_blocks)))

    def write_state(self, mamba_state, dest_blocks):
        self.written.append(tuple(dest_blocks))
        if self._timeline is not None:
            self._timeline.append(("write_state", tuple(dest_blocks)))

    def write_checkpoint(self, mamba_state, ckpt_blocks):
        self.written.append(("ckpt", tuple(ckpt_blocks)))
        if self._timeline is not None:
            self._timeline.append(("write_checkpoint", tuple(ckpt_blocks)))


def _make_prefill_wrapper(
    *,
    cls=Qwen36ForCausalLM,
    max_batch_size=4,
    block_size=1024,
    vocab_size=16,
    warm_buckets=(1, 4),
    pt_w=64,
    timeline=None,
    exported_dram=False,
):
    wrapper = cls.__new__(cls)
    wrapper.data_parallel = 1
    if exported_dram:
        wrapper._kv_transfer_dram_exported = True
    gdn_blocks = _FakeGdnBlocks(block_size=block_size, timeline=timeline)
    rope = SimpleNamespace(rope_delta=7)
    prefill_calls = []

    def _fake_prefill_traced_chunked(tokens, pt, **kwargs):
        prefill_calls.append((tokens.clone(), pt.clone(), dict(kwargs)))
        on_chunk = kwargs.get("on_chunk")
        if on_chunk is not None:
            on_chunk("fake_hidden_last_row", kwargs.get("start_pos", 0), kwargs.get("actual_len"))
        return "fake_prefill_logits"

    model = SimpleNamespace(
        args=SimpleNamespace(
            max_batch_size=max_batch_size,
            vocab_size=vocab_size,
            image_token_id=151655,
            video_token_id=151656,
        ),
        gdn_blocks=gdn_blocks,
        rope=rope,
        mesh_device="fake_mesh",
        prefill_chunk_size=2048,
        hold_masked_trace_inputs=lambda _flag: None,
        release_masked_trace_inputs=lambda: None,
        prefill_traced_chunked=_fake_prefill_traced_chunked,
    )
    wrapper.model = [model]
    wrapper._bucket_trace_store = {}
    for b in warm_buckets:
        ids = defaultdict(lambda: None)
        ids[False] = {0: f"trace_{b}"}
        inputs = defaultdict(lambda: None)
        inputs[False] = [(None, None, None, torch.zeros((b, pt_w), dtype=torch.int32))]
        wrapper._bucket_trace_store[b] = (ids, inputs, defaultdict(lambda: None), {})

    decode_calls = []

    def _fake_decode_forward(tokens, start_pos, **kwargs):
        decode_calls.append((tokens.clone(), start_pos.clone(), kwargs))
        out = torch.arange(tokens.shape[0] * vocab_size, dtype=torch.float32).reshape(tokens.shape[0], 1, vocab_size)
        return out, None

    wrapper.decode_forward = _fake_decode_forward
    return wrapper, model, gdn_blocks, decode_calls, prefill_calls


def _make_mamba_state(starts, dests, checkpoints=None, checkpoint_positions=None):
    rows = len(starts)
    groups = []
    for g in range(len(starts[0])):
        groups.append(
            SimpleNamespace(
                layer_names=(f"model.layers.{g}.linear_attn",),
                start_blocks=torch.tensor([starts[r][g] for r in range(rows)], dtype=torch.int32),
                windows=torch.tensor([[dests[r][g]] for r in range(rows)], dtype=torch.int32),
                checkpoint_blocks=(
                    None
                    if checkpoints is None
                    else torch.tensor([[checkpoints[r][g]] for r in range(rows)], dtype=torch.int32)
                ),
            )
        )
    return SimpleNamespace(
        groups=tuple(groups),
        checkpoint_positions=(
            None
            if checkpoint_positions is None
            else torch.tensor([[p] for p in checkpoint_positions], dtype=torch.int32)
        ),
    )


def _patch_ttnn_prefill_events(monkeypatch, *, vocab_size=16, timeline=None):
    import models.demos.blackhole.qwen36.tt.qwen36_vllm as qv

    counter = [0]

    def _record_event(_dev, _cq):
        ev = f"ev{counter[0]}"
        counter[0] += 1
        if timeline is not None:
            timeline.append(("record_event", ev))
        return ev

    def _sync_event(ev):
        if timeline is not None:
            timeline.append(("event_synchronize", ev))

    monkeypatch.setattr(qv, "_replica_read", lambda _x: "host_prefill_tensor")
    monkeypatch.setattr(qv.ttnn, "deallocate", lambda _x: None, raising=False)
    monkeypatch.setattr(qv.ttnn, "record_event", _record_event, raising=False)
    monkeypatch.setattr(qv.ttnn, "event_synchronize", _sync_event, raising=False)
    monkeypatch.setattr(
        qv.ttnn,
        "to_torch",
        lambda payload: torch.full((1, 1, vocab_size), 42.0) if payload == "host_prefill_tensor" else payload,
        raising=False,
    )


@pytest.mark.parametrize(
    ("prompt_len", "start_block", "dest_block"),
    [
        (37, 4, 4),  # unaligned mid-block (start=36)
        (1024, 5, 5),  # unaligned end of block (start=1023, 1023 % 1024 != 0)
    ],
)
def test_prefill_forward_routes_unaligned_one_token_tail_to_decode_forward(
    monkeypatch, prompt_len, start_block, dest_block
):
    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    wrapper, model, gdn_blocks, decode_calls, prefill_calls = _make_prefill_wrapper(
        max_batch_size=4, block_size=1024, pt_w=64
    )

    tokens = torch.arange(1, prompt_len + 1, dtype=torch.long).reshape(1, prompt_len)
    page_table = torch.tensor([[11, 12, 13, 14]], dtype=torch.int32)
    mamba_state = _make_mamba_state(starts=[[start_block, start_block + 1]], dests=[[dest_block, dest_block + 1]])

    logits, deltas = wrapper.prefill_forward(
        tokens,
        page_table,
        kv_cache="fake_kv",
        prompt_lens=torch.tensor([prompt_len], dtype=torch.int32),
        start_pos=torch.tensor([prompt_len - 1], dtype=torch.int32),
        mamba_state=mamba_state,
    )

    assert logits.shape == (1, 1, 16)
    assert torch.equal(deltas, torch.zeros(1, dtype=torch.long))
    assert model.rope.rope_delta == 0
    assert prefill_calls == []
    assert len(decode_calls) == 1
    tok_in, pos_in, kw = decode_calls[0]
    assert tok_in.shape == (1, 1)
    assert int(tok_in[0, 0]) == prompt_len
    assert int(pos_in[0]) == prompt_len - 1
    assert kw["enable_trace"] is True
    assert kw["sampling_params"] is None
    assert kw["reload_inputs"] is True
    assert kw["reload_page_table"] is True
    assert kw["page_table"].shape == (1, 64)
    assert kw["page_table"][0, :4].tolist() == [11, 12, 13, 14]
    assert kw["mamba_state"].groups[0].start_blocks.tolist() == [start_block]
    assert kw["mamba_state"].groups[0].windows.tolist() == [[dest_block]]
    assert gdn_blocks.released is True


@pytest.mark.parametrize(
    ("start", "prompt_len"),
    [
        (1024, 1025),  # aligned prefix hit or P/D boundary + 1
        (4096, 4097),  # local chunked prefill 4096 + 1 final token
    ],
)
def test_block_aligned_one_token_chunk_uses_normal_prefill_and_preserves_mtp_hook(monkeypatch, start, prompt_len):
    """A block-aligned 1-token continuation (e.g. local MTP 4096 + 1 chunk or aligned prefix hit)
    stays on prefill_traced_chunked so _prefill_chunk_hook delivers the final hidden row to MTP."""
    _patch_ttnn_prefill_events(monkeypatch)
    wrapper, _, gdn_blocks, decode_calls, prefill_calls = _make_prefill_wrapper(
        cls=Qwen36MTPContractForCausalLM, max_batch_size=4, block_size=1024
    )
    hook_calls = []
    finished = []
    fake_engine = SimpleNamespace(
        prefill_over_pending=lambda _slots: None,
        finish_prefill=lambda slot, end, ended: finished.append((slot, end, ended)),
    )
    wrapper._ensure_ready = lambda _kv=None: fake_engine
    wrapper._prefill_chunk_hook = lambda u, row_tokens, pt_row, ms, kw: lambda hidden, a, b: hook_calls.append(
        (u, hidden, a, b)
    )
    # Restore real MTP decode_forward to prove the aligned 1-token chunk never calls it.
    wrapper.decode_forward = Qwen36MTPContractForCausalLM.decode_forward.__get__(wrapper, Qwen36MTPContractForCausalLM)

    tokens = torch.arange(1, prompt_len + 1, dtype=torch.long).reshape(1, prompt_len)
    page_table = torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.int32)
    mamba_state = _make_mamba_state(starts=[[5, 6]], dests=[[9, 10]])

    logits, _ = wrapper.prefill_forward(
        tokens,
        page_table,
        kv_cache="fake_kv",
        prompt_lens=torch.tensor([prompt_len], dtype=torch.int32),
        start_pos=torch.tensor([start], dtype=torch.int32),
        mamba_state=mamba_state,
    )

    assert logits.shape == (1, 1, 16)
    assert decode_calls == []
    assert len(prefill_calls) == 1
    assert prefill_calls[0][2]["start_pos"] == start
    assert prefill_calls[0][2]["actual_len"] == prompt_len
    assert hook_calls == [(0, "fake_hidden_last_row", start, prompt_len)]
    assert gdn_blocks.restored == [(5, 6)]
    assert gdn_blocks.written == [(9, 10)]
    assert finished == [(0, prompt_len, True)]


def test_prefill_waits_for_final_gdn_write_when_dram_exported_for_pd(monkeypatch):
    """When get_kv_transfer_layout exported DRAM for NIXL P/D, prefill_forward records and waits
    on its completion event AFTER write_checkpoint and write_state so neither pull nor push can
    expose stale GDN state over RDMA. Local execution keeps the existing overlap."""
    local_timeline = []
    _patch_ttnn_prefill_events(monkeypatch, timeline=local_timeline)
    local_wrapper, _, _, _, _ = _make_prefill_wrapper(timeline=local_timeline, exported_dram=False)
    tokens = torch.arange(1, 150, dtype=torch.long).reshape(1, 149)
    pt = torch.tensor([[1, 2]], dtype=torch.int32)
    ms = _make_mamba_state(starts=[[0, 0]], dests=[[7, 8]])
    local_wrapper.prefill_forward(
        tokens, pt, kv_cache="fake_kv", prompt_lens=torch.tensor([149], dtype=torch.int32), mamba_state=ms
    )
    assert local_timeline == [
        ("record_event", "ev0"),
        ("write_state", (7, 8)),
        ("event_synchronize", "ev0"),
    ]

    pd_timeline = []
    _patch_ttnn_prefill_events(monkeypatch, timeline=pd_timeline)
    pd_wrapper, _, _, _, _ = _make_prefill_wrapper(timeline=pd_timeline, exported_dram=True)
    pd_wrapper.prefill_forward(
        tokens, pt, kv_cache="fake_kv", prompt_lens=torch.tensor([149], dtype=torch.int32), mamba_state=ms
    )
    assert pd_timeline == [
        ("write_state", (7, 8)),
        ("record_event", "ev0"),
        ("event_synchronize", "ev0"),
    ]


def test_prefill_one_token_tail_pads_to_bmax_when_bucketing_disabled(monkeypatch):
    monkeypatch.setenv("TT_DECODE_BUCKETING", "0")
    wrapper, _, _, decode_calls, _ = _make_prefill_wrapper(max_batch_size=4, warm_buckets=(4,), pt_w=32)

    tokens = torch.arange(1, 10, dtype=torch.long).reshape(1, 9)
    page_table = torch.tensor([[7, 8]], dtype=torch.int32)
    mamba_state = _make_mamba_state(starts=[[3]], dests=[[3]])

    wrapper.prefill_forward(
        tokens,
        page_table,
        kv_cache="fake_kv",
        prompt_lens=torch.tensor([9], dtype=torch.int32),
        start_pos=torch.tensor([8], dtype=torch.int32),
        mamba_state=mamba_state,
    )

    assert len(decode_calls) == 1
    tok_in, pos_in, kw = decode_calls[0]
    assert tok_in.shape == (4, 1)
    assert pos_in.tolist() == [8, -1, -1, -1]
    assert kw["enable_trace"] is True
    assert kw["page_table"].shape == (4, 32)
    assert kw["page_table"][0, :2].tolist() == [7, 8]
    assert kw["page_table"][1:].sum().item() == 0


def test_prefill_one_token_tail_rejects_unexpected_checkpoint(monkeypatch):
    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    wrapper, _, _, _, _ = _make_prefill_wrapper()
    tokens = torch.arange(1, 1025, dtype=torch.long).reshape(1, 1024)
    page_table = torch.tensor([[7, 8]], dtype=torch.int32)
    mamba_state = _make_mamba_state(
        starts=[[3, 4]],
        dests=[[5, 6]],
        checkpoints=[[13, 14]],
        checkpoint_positions=[1024],
    )

    with pytest.raises(ValueError, match="cannot carry a prefill checkpoint"):  # allow-pytest.raises: host test
        wrapper.prefill_forward(
            tokens,
            page_table,
            kv_cache="fake_kv",
            prompt_lens=torch.tensor([1024], dtype=torch.int32),
            start_pos=torch.tensor([1023], dtype=torch.int32),
            mamba_state=mamba_state,
        )


def test_prefill_one_token_tail_refuses_multimodal_placeholder_tokens(monkeypatch):
    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    wrapper, _, _, _, _ = _make_prefill_wrapper()
    tokens = torch.tensor([[1, 2, 151655, 4, 5]], dtype=torch.long)
    page_table = torch.tensor([[7]], dtype=torch.int32)
    mamba_state = _make_mamba_state(starts=[[3]], dests=[[3]])

    with pytest.raises(ValueError, match="image or video placeholder tokens"):  # allow-pytest.raises: host test
        wrapper.prefill_forward(
            tokens,
            page_table,
            kv_cache="fake_kv",
            prompt_lens=torch.tensor([5], dtype=torch.int32),
            start_pos=torch.tensor([4], dtype=torch.int32),
            mamba_state=mamba_state,
        )


def test_prefill_forward_mixed_batch_normal_with_checkpoint_and_one_token_tail(monkeypatch):
    """Mixed batch where row 0 is a normal prefill with a checkpoint at 1024 and row 1 is an
    unaligned 1-token tail without a checkpoint (checkpoint_pos=0)."""
    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    timeline = []
    _patch_ttnn_prefill_events(monkeypatch, timeline=timeline)
    wrapper, _, gdn_blocks, decode_calls, _ = _make_prefill_wrapper(
        max_batch_size=4, vocab_size=16, timeline=timeline, exported_dram=True
    )

    tokens = torch.arange(1, 3001, dtype=torch.long).reshape(2, 1500)
    page_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    mamba_state = _make_mamba_state(
        starts=[[0, 0], [5, 6]],
        dests=[[7, 8], [5, 6]],
        checkpoints=[[11, 12], [0, 0]],
        checkpoint_positions=[1024, 0],
    )

    logits, _ = wrapper.prefill_forward(
        tokens,
        page_table,
        kv_cache="fake_kv",
        prompt_lens=torch.tensor([1500, 10], dtype=torch.int32),
        start_pos=torch.tensor([0, 9], dtype=torch.int32),
        mamba_state=mamba_state,
    )

    assert logits.shape == (2, 1, 16)
    assert torch.all(logits[0, 0] == 42.0)
    assert torch.equal(logits[1, 0], torch.arange(16, dtype=torch.float32))
    assert len(decode_calls) == 1
    assert gdn_blocks.written == [("ckpt", (11, 12)), (7, 8)]
    assert timeline == [
        ("write_checkpoint", (11, 12)),
        ("write_state", (7, 8)),
        ("record_event", "ev0"),
        ("event_synchronize", "ev0"),
    ]


def test_raw_block_copy_preserves_gdn_fp32_pages_across_arbitrary_block_ids():
    """Emulate NIXL direct-DRAM transfer copying raw block bytes from src_block on P to dst_block on D.

    When GdnBlockLayout.fp32_slices_are_blocks is True, every DRAM bank's float32 page slice for
    block B sits at the exact same bank-relative byte offset inside block B, so copying raw KV
    block bytes from block 3 on P to block 14 on D preserves every GDN float32 page identically.
    """
    layout = plan_gdn_block_layout(
        block_size=1024,
        kv_heads=_KV_HEADS_LOCAL,
        head_dim=_HEAD_DIM,
        kv_bf8=False,
        dims=_DIMS_TP4,
    )
    assert layout.fp32_slices_are_blocks is True

    banks = layout.banks
    num_blocks = 20
    bank_bytes = layout.bank_bytes
    src_block, dst_block = 3, 14

    p_dram = torch.zeros((banks, num_blocks, bank_bytes), dtype=torch.uint8)
    d_dram = torch.zeros((banks, num_blocks, bank_bytes), dtype=torch.uint8)

    # Stamp every float32 page of src_block on P with its unique logical page index.
    fp32_per_block = banks * (bank_bytes // FP32_PAGE_BYTES)
    page_bytes = FP32_PAGE_BYTES
    expected = {}
    for local_page in range(fp32_per_block):
        global_page = src_block * fp32_per_block + local_page
        bank = global_page % banks
        in_bank_page = global_page // banks
        byte_off = in_bank_page * page_bytes
        block_id = byte_off // bank_bytes
        rel_off = byte_off % bank_bytes
        assert block_id == src_block
        payload = torch.full((page_bytes,), (local_page + 1) % 251, dtype=torch.uint8)
        p_dram[bank, block_id, rel_off : rel_off + page_bytes] = payload
        expected[local_page] = payload

    # NIXL transfers the contiguous per-bank slice of src_block into dst_block (different parity!).
    d_dram[:, dst_block, :] = p_dram[:, src_block, :]

    # Verify D reads back the exact same payload at dst_block's global float32 page indices.
    for local_page in range(fp32_per_block):
        global_page = dst_block * fp32_per_block + local_page
        bank = global_page % banks
        in_bank_page = global_page // banks
        byte_off = in_bank_page * page_bytes
        block_id = byte_off // bank_bytes
        rel_off = byte_off % bank_bytes
        assert block_id == dst_block
        actual = d_dram[bank, block_id, rel_off : rel_off + page_bytes]
        assert torch.equal(actual, expected[local_page])
