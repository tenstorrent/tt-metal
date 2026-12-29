# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Model-specific drafter K ordering in the shared producer's PCC validation."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.runners import prefill_producer


@pytest.fixture
def dflash_table():
    # Five draft layers follow two target rows; only the draft rows are populated.
    config = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
    config.num_layers = 7
    config.num_slots = 2
    config.max_sequence_length = 32
    config.chunk_n_tokens = 32
    config.chunk_size_bytes = 4352
    table = ttnn.experimental.disaggregation.KvChunkAddressTable(
        {f"dflash_{kind}_h{head:02d}": config for kind in ("k", "v") for head in range(8)}
    )
    location = ttnn.experimental.disaggregation.KvCacheLocation()
    location.device_group_index = table.add_device_group([ttnn.FabricNodeId(ttnn.MeshId(0), 0)])
    location.noc_addr = 0x1000
    location.size_bytes = 4352
    for config_id in range(table.num_configs()):
        for layer in range(2, 7):
            table.set(layer, 0, 1, location, config_id)
    return table


def test_producer_draft_pcc_uses_model_rope_layout_and_rejects_corruption(dflash_table, monkeypatch, tmp_path):
    table = dflash_table
    generator = torch.Generator().manual_seed(17)
    golden_k = torch.randn(5, 8, 32, 128, generator=generator)
    golden_v = torch.randn(5, 8, 32, 128, generator=generator)
    save_file({"k_cache": golden_k}, tmp_path / "k_cache.safetensors")
    save_file({"v_cache": golden_v}, tmp_path / "v_cache.safetensors")

    # HF goldens use half-split K. DSpark stores adjacent RoPE pairs.
    actual_k = torch.stack((golden_k[..., :64], golden_k[..., 64:]), dim=-1).flatten(-2)
    actual = {
        table.config_id_of(f"dflash_{kind}_h{head:02d}"): values[:, head]
        for kind, values in (("k", actual_k), ("v", golden_v))
        for head in range(8)
    }

    def read_slice(kv_table, device_map, config_id, layer, slot, read_len, head_dim, decoder):
        assert kv_table is table
        assert (slot, read_len, head_dim) == (1, 32, 128)
        return actual[config_id][layer - 2, :read_len]

    monkeypatch.setattr(prefill_producer, "ADAPTER", get_adapter("kimi_k3"))
    monkeypatch.setattr(prefill_producer, "_read_device_map", lambda *args, **kwargs: {0: 0})
    monkeypatch.setattr(prefill_producer, "_resolve_unique_id", lambda *args: 0)
    monkeypatch.setattr(prefill_producer, "_read_kv_slice", read_slice)
    monkeypatch.setattr(prefill_producer, "_read_slot_kv_and_check_pcc", lambda *args, **kwargs: {"target": 1.0})
    monkeypatch.setenv("PREFILL_DFLASH_GOLDEN_KV_DIR", str(tmp_path))
    monkeypatch.setenv("PREFILL_DFLASH_PCC", "0.99")
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path))
    stats = SimpleNamespace(resident={1: SimpleNamespace(real_len=32)})
    assert prefill_producer._verify_resident_slots(table, stats, 0.99, {1: str(tmp_path)})

    actual_k[-1, -1].neg_()
    assert not prefill_producer._verify_resident_slots(table, stats, 0.99, {1: str(tmp_path)})


def test_dflash_caches_are_local_handles_dflash_latent(monkeypatch):
    """``_dflash_caches_are_local`` must recognize MLA's single ``dflash_latent`` config on the tail host
    and return False on non-tail hosts whose local device_map lacks the tail's chips."""
    cfg = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
    cfg.num_layers = 98
    cfg.num_slots = 2
    cfg.max_sequence_length = 32
    cfg.chunk_n_tokens = 32
    cfg.chunk_size_bytes = 19584
    table = ttnn.experimental.disaggregation.KvChunkAddressTable({"dflash_latent": cfg})
    other_loc = ttnn.experimental.disaggregation.KvCacheLocation()
    other_loc.device_group_index = table.add_device_group([ttnn.FabricNodeId(ttnn.MeshId(0), 0)])
    other_loc.noc_addr = 0x1000
    other_loc.size_bytes = 19584
    tail_loc = ttnn.experimental.disaggregation.KvCacheLocation()
    tail_node = ttnn.FabricNodeId(ttnn.MeshId(7), 3)
    table.set_fabric_node_host(tail_node, host_name="host-0000000a")
    tail_loc.device_group_index = table.add_device_group([tail_node])
    tail_loc.noc_addr = 0x2000
    tail_loc.size_bytes = 19584
    for layer in range(93, 98):
        table.set(layer, 0, 1, tail_loc, 0)

    assert prefill_producer._dflash_caches_are_local(table, {(7, 3): 3}, slot_id=1) is True
    assert prefill_producer._dflash_caches_are_local(table, {(0, 0): 0}, slot_id=1) is False

    # Both seam ranks can resolve the published replica, but only its host can read it.
    monkeypatch.setattr(prefill_producer, "_MULTI_HOST_STAGES", True)
    monkeypatch.setattr(prefill_producer, "_host_tag_int", lambda: 10)
    assert prefill_producer._dflash_caches_are_local(table, {(7, 3): 3}, slot_id=1) is True
    monkeypatch.setattr(prefill_producer, "_host_tag_int", lambda: 11)
    assert prefill_producer._dflash_caches_are_local(table, {(7, 3): 3}, slot_id=1) is False


def test_dflash_latent_seam_host_probing_and_masked_pcc(tmp_path):
    """Two-host seam stage (sc4_rr): _dflash_caches_are_local probes past pos=0, and
    dflash_latent_table_pcc_check scores only the rows residing on this host's chips."""
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import dflash_latent_table_pcc_check

    cfg = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
    cfg.num_layers = 98
    cfg.num_slots = 1
    cfg.max_sequence_length = 64
    cfg.chunk_n_tokens = 32
    cfg.chunk_size_bytes = 19584
    table = ttnn.experimental.disaggregation.KvChunkAddressTable({"dflash_latent": cfg})
    host_a = ttnn.experimental.disaggregation.KvCacheLocation()
    host_a.device_group_index = table.add_device_group([ttnn.FabricNodeId(ttnn.MeshId(7), 0)])
    host_a.noc_addr = 0x1000
    host_a.size_bytes = 19584
    host_b = ttnn.experimental.disaggregation.KvCacheLocation()
    host_b.device_group_index = table.add_device_group([ttnn.FabricNodeId(ttnn.MeshId(7), 8)])
    host_b.noc_addr = 0x2000
    host_b.size_bytes = 19584
    for layer in range(93, 98):
        table.set(layer, 0, 0, host_a, 0)
        table.set(layer, 32, 0, host_b, 0)

    # Host B owns only pos >= 32; probing must find it past pos=0.
    assert prefill_producer._dflash_caches_are_local(table, {(7, 8): 8}, slot_id=0) is True
    assert prefill_producer._dflash_caches_are_local(table, {(0, 0): 0}, slot_id=0) is False

    gen = torch.Generator().manual_seed(23)
    golden = torch.randn(5, 64, 576, generator=gen)
    save_file({"latent_cache": golden}, tmp_path / "latent_cache.safetensors")

    def read_masked(config_id, layer, slot, read_len, latent_dim):
        rows = torch.zeros(read_len, latent_dim)
        avail = torch.zeros(read_len, dtype=torch.bool)
        rows[32:64] = golden[layer - 93, 32:64]
        avail[32:64] = True
        return rows, avail

    pcc = dflash_latent_table_pcc_check(
        table,
        slot_id=0,
        real_len=64,
        read_config_slice=lambda *a, **kw: pytest.fail("masked reader should be used"),
        read_config_slice_masked=read_masked,
        threshold=0.99,
        golden_dir=str(tmp_path),
    )
    assert pcc is not None and pcc >= 0.9999


def test_dflash_latent_table_pcc_skips_gqa_golden_dir(tmp_path):
    """When golden_dir points to a GQA golden (k_cache/v_cache, no latent_cache.safetensors), MLA table PCC
    must return None (unchecked) rather than raising FileNotFoundError."""
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import dflash_latent_table_pcc_check

    cfg = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
    cfg.num_layers = 98
    cfg.num_slots = 1
    cfg.max_sequence_length = 32
    cfg.chunk_n_tokens = 32
    cfg.chunk_size_bytes = 19584
    table = ttnn.experimental.disaggregation.KvChunkAddressTable({"dflash_latent": cfg})
    (tmp_path / "k_cache.safetensors").write_bytes(b"gqa")

    assert (
        dflash_latent_table_pcc_check(
            table,
            slot_id=0,
            real_len=32,
            read_config_slice=lambda *a, **kw: pytest.fail("should not read cache without latent golden"),
            threshold=0.9,
            golden_dir=str(tmp_path),
        )
        is None
    )


def test_snapshot_readback_uses_local_shard(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import read_slot_dflash_latent

    monkeypatch.setenv("PREFILL_STAGE_HOSTS", "1,2,1")
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 4)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 2)
    monkeypatch.setattr(ttnn, "slice", lambda t, *args, **kw: t)
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: [None] * 8 + [t] * 8)
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    cache = torch.randn(1, 1, 64, 576)
    actual = read_slot_dflash_latent(
        SimpleNamespace(shape=(4, 4)),
        cache,
        chunk_size_global=2560,
        num_layers=1,
        slot_id=0,
        out_len=17,
        sliding_window=64,
    )
    assert torch.equal(actual, cache[:, 0, :17])


@pytest.mark.parametrize("end", [17, 64, 101])
@pytest.mark.parametrize("masked", [False, True])
def test_dflash_snapshot_scores_only_resident_suffix(tmp_path, monkeypatch, expect_error, end, masked):
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import (
        dflash_latent_table_pcc_check,
        read_slot_dflash_latent,
    )

    disagg = ttnn.experimental.disaggregation
    cfg = disagg.KvChunkAddressTableConfig()
    cfg.num_slots, cfg.num_layers = 2, 2
    cfg.max_sequence_length, cfg.chunk_n_tokens, cfg.chunk_size_bytes = 64, 32, 19584
    cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
    table = disagg.KvChunkAddressTable({"dflash_latent": cfg})
    location = disagg.KvCacheLocation()
    location.device_group_index = table.add_device_group([ttnn.FabricNodeId(ttnn.MeshId(0), 0)])
    location.noc_addr, location.size_bytes = 0x1000, 19584
    for layer in range(2):
        for pos in (0, 32):
            table.set(layer, pos, 1, location, 0)

    monkeypatch.setenv("PREFILL_DFLASH_PCC_TOKENS", str(end))
    monkeypatch.setattr(prefill_producer, "MAX_SEQ_LEN", 256, raising=False)
    monkeypatch.setattr(prefill_producer, "CHUNK_SIZE", 32, raising=False)
    monkeypatch.setattr(prefill_producer, "FORWARD_CHUNKS", 1, raising=False)
    monkeypatch.setenv("PREFILL_PRODUCER_WARMUP_CHUNKS", "1")
    traces = {0: tmp_path}
    pushes = prefill_producer._warmup_pushes(SimpleNamespace(num_users=1), table, traces, {tmp_path: range(256)})
    assert traces[1] == traces[0]
    assert [(p.slot_id, p.actual_start, p.actual_end) for p in pushes] == [
        (0, 0, 32),
        *((1, i, min(i + 32, end)) for i in range(0, end, 32)),
    ]
    with expect_error(ValueError, "spare slot"):
        prefill_producer._warmup_pushes(SimpleNamespace(num_users=2), table, traces, {tmp_path: range(256)})

    golden = torch.randn(2, end, 576, generator=torch.Generator().manual_seed(21))
    save_file({"latent_cache": golden}, tmp_path / "latent_cache.safetensors")
    cache = torch.full((4, 1, 64, 576), torch.nan)
    ring = cache[2:, 0]
    for pos in range(end):
        ring[:, pos % 64] = golden[:, pos]

    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: [t])
    monkeypatch.setattr(ttnn, "slice", lambda t, lo, hi, **kw: t[lo[0] : hi[0]])
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    actual = read_slot_dflash_latent(
        SimpleNamespace(shape=(4, 4)),
        cache,
        chunk_size_global=2560,
        num_layers=2,
        slot_id=1,
        out_len=end,
        sliding_window=64,
    )
    assert torch.equal(actual, golden[:, -64:])

    def read(config, layer, slot, length, width):
        assert (config, slot, width) == (0, 1, 576)
        assert length == (32 if end < 32 else 64)
        rows = ring[layer, :length]
        if masked:
            avail = torch.arange(length) % 3 != 0
            return rows.masked_fill(~avail[:, None], torch.nan), avail
        return rows

    def score(real_len):
        return dflash_latent_table_pcc_check(
            table,
            slot_id=1,
            real_len=real_len,
            read_config_slice=read,
            read_config_slice_masked=read if masked else None,
            threshold=0.99,
            golden_dir=tmp_path,
        )

    def verify_probe():
        # The verifier still checks the measured slot. The drafter's golden ends before that request does.
        monkeypatch.setattr(prefill_producer, "ADAPTER", get_adapter("kimi_k3_1"))
        monkeypatch.setattr(prefill_producer, "_read_device_map", lambda *args, **kw: {0: 0})
        monkeypatch.setattr(prefill_producer, "_resolve_unique_id", lambda *args: 0)
        monkeypatch.setattr(prefill_producer, "_read_slot_kv_and_check_pcc", lambda *args, **kw: {"target": 1.0})
        monkeypatch.setattr(prefill_producer, "_read_kv_slice_masked", lambda table, devices, *args: read(*args[:-1]))
        monkeypatch.setenv("PREFILL_DFLASH_GOLDEN_KV_DIR", str(tmp_path))
        monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path))
        stats = SimpleNamespace(resident={0: SimpleNamespace(real_len=256)})
        return prefill_producer._verify_resident_slots(table, stats, 0.99, {0: tmp_path})

    assert score(end) > 0.999
    if masked:
        assert verify_probe()
    ring[-1, :, 512:].neg_()
    assert score(end) < 0.99
    if masked:
        assert not verify_probe()
    with expect_error(ValueError, "need positions"):
        score(end + 64)


@pytest.mark.parametrize("lengths", [(5632, 8192), (5632, 1024, 1536, 8192)])
def test_packed_snapshot_checks_each_slot_and_an_empty_tail(monkeypatch, tmp_path, expect_error, lengths):
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill import dflash_kv_validation

    n = len(lengths)
    cfg = SimpleNamespace(num_slots=n + 1, tensor_type=ttnn.experimental.disaggregation.KvChunkTensorType.Snapshot)
    table = SimpleNamespace(config_id_of=lambda name: 0, config=lambda idx: cfg)
    monkeypatch.setenv("PREFILL_DFLASH_PCC_TOKENS", ",".join(map(str, lengths)))
    monkeypatch.setenv("PREFILL_PRODUCER_WARMUP_CHUNKS", "10")
    monkeypatch.setattr(prefill_producer, "MAX_SEQ_LEN", 1064960, raising=False)
    monkeypatch.setattr(prefill_producer, "CHUNK_SIZE", 2560, raising=False)
    monkeypatch.setattr(prefill_producer, "FORWARD_CHUNKS", n, raising=False)
    traces = {0: tmp_path}
    pools = {tmp_path: range(8192)}
    pushes = prefill_producer._warmup_pushes(SimpleNamespace(num_users=1), table, traces, pools)
    assert traces == dict.fromkeys(range(n + 1), tmp_path)
    forwards = [prefill_producer._partial_runs_last(pushes[i : i + n]) for i in range(0, len(pushes), n)]
    slots = set(range(1, n + 1))
    assert any({p.slot_id for p in forward} == slots for forward in forwards)
    assert len(forwards[-1]) == n - 1
    assert forwards[-1][-1].actual_end == 8192
    for slot, length in enumerate(lengths, start=1):
        assert [(p.actual_start, p.actual_end) for p in pushes if p.slot_id == slot] == [
            (start, min(start + 2560, length)) for start in range(0, length, 2560)
        ]
    with expect_error(ValueError, "spare slot"):
        prefill_producer._warmup_pushes(SimpleNamespace(num_users=2), table, traces, pools)

    scores = dict.fromkeys(slots, 1.0)
    checked = []

    def check(table, slot, length, **kwargs):
        checked.append((slot, length))
        return scores[slot]

    monkeypatch.setattr(prefill_producer, "ADAPTER", get_adapter("kimi_k3_1"))
    monkeypatch.setattr(prefill_producer, "_read_device_map", lambda *args, **kw: {0: 0})
    monkeypatch.setattr(prefill_producer, "_config_names", lambda table: ["dflash_latent"])
    monkeypatch.setattr(prefill_producer, "_dflash_caches_are_local", lambda *args, **kw: True)
    monkeypatch.setattr(prefill_producer, "_read_slot_kv_and_check_pcc", lambda *args, **kw: {"target": 1.0})
    monkeypatch.setattr(dflash_kv_validation, "dflash_kv_table_pcc_check", check)
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path))
    stats = SimpleNamespace(resident={0: SimpleNamespace(real_len=1064960)})
    assert prefill_producer._verify_resident_slots(table, stats, 0.99, traces)
    assert checked == list(enumerate(lengths, start=1))
    for bad_slot in scores:
        scores[bad_slot] = 0.0
        assert not prefill_producer._verify_resident_slots(table, stats, 0.99, traces)
        scores[bad_slot] = 1.0
