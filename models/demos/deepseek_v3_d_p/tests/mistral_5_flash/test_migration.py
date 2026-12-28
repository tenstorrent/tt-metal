# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.common.prefill.runners.migration import device_map_rank_sidecar_path
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layer_state import (
    audit_table,
    build_table,
    stages,
    verify_table,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import worker_state
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import CONFIGS, KvLayout
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import stage_counts, validate_slab_ranges
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import DEPTH
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import check_worker_output, count_worker_output


@pytest.mark.parametrize(
    "users,depth,width",
    [(2, 2560 + 32, 1)]
    + (
        [
            pytest.param(FlashConfig.MAX_USERS, DEPTH, width, marks=pytest.mark.timeout(1200), id=f"full-f{width}")
            for width in (1, 4)
        ]
        if os.getenv("M5_FULL_TABLE") == "1"
        else []
    ),
)
def test_table(tmp_path, cfg, monkeypatch, users, depth, width):
    from models.demos.deepseek_v3_d_p.tests.test_kv_chunk_table import check_hybrid_table

    monkeypatch.setenv("PREFILL_HF_MODEL", str(Path(__file__).resolve().parent / "fixtures"))
    table, records = verify_table(tmp_path, users=users, depth=depth, width=width)
    if depth == DEPTH:
        assert sum(r["entries"] for r in records) == 807_232 * users
        assert all(r["owners"] == 16 for r in records)
    layout = KvLayout(cfg, range(52), 1048576, 16)
    check_hybrid_table(
        table, "mistral_5_flash", layout.dsa, layout.gdp, kv_bytes=32 * 704, indexed=True, window=28160, users=users
    )
    assert [layout.tokens(i) for i in range(4)] == [32, 32, 352, 64]
    assert [layout.extent(i) for i in range(4)] == [1048576] * 2 + [28160, 28160]
    assert [layout.segments(i) for i in (2, 3)] == [80, 440]


def _read_map(path, count):
    rows = [tuple(map(int, line.split())) for line in Path(path).read_text().splitlines() if line.strip()]
    devices = {(mesh, chip): uid for mesh, chip, uid in rows}
    if len(rows) != count or len(devices) != count or len(set(devices.values())) != count:
        raise ValueError(f"Expected {count} distinct chips in {path}")
    return devices


def exported_nodes(path):
    # Preserve the row-major order of each rank sidecar. The shared file sorts by fabric ID.
    ranks = [_read_map(device_map_rank_sidecar_path(str(path), r), 16) for r in range(2)]
    if ranks[0] | ranks[1] != _read_map(path, 32):
        raise ValueError("Merged device map differs from the stage maps")
    return [list(m) for m in ranks]


def test_export_sidecars_preserve_stage_order(tmp_path, expect_error):
    path = tmp_path / "mesh.json"
    rows = [f"{rank} {chip} {rank * 16 + chip}\n" for rank in range(2) for chip in range(16)]
    path.write_text("".join(rows))
    for rank in (0, 1):
        Path(f"{path}.r{rank}").write_text("".join(reversed(rows[16 * rank : 16 * (rank + 1)])))
    assert exported_nodes(path) == [[(r, c) for c in reversed(range(16))] for r in (0, 1)]
    path.write_text("".join([*rows[:-1], "1 15 33\n"]))
    with expect_error(ValueError, "Merged device map"):
        exported_nodes(path)
    path.write_text("".join([*rows[:-1], "1 15 0\n"]))
    with expect_error(ValueError, "Expected 32 distinct chips"):
        exported_nodes(path)


def test_export_rejects_foreign_stage_or_base(expect_error, cfg):
    metadata = stages()
    lay = KvLayout(cfg, range(52), 2560, 1)
    table = build_table(cfg, metadata, users=1, depth=2560)
    nodes = [[(r, c) for c in range(16)] for r in range(2)]
    with expect_error(ValueError, "Wrong owner or address"):
        audit_table(table, lay, nodes[::-1])
    with expect_error(ValueError, "differ from the supplied stage"):
        audit_table(table, lay, nodes, bases=[[0] * 4] * 2)
    with expect_error(ValueError, "Expected two disjoint"):
        audit_table(table, lay, nodes[:1] * 2)


@pytest.mark.parametrize("users", [1, 3, 16, 31, 32, 63, 64])
@pytest.mark.parametrize("width", [1, 4])
def test_allocation_and_capacity_agree(users, width, expect_error, cfg):
    lay = KvLayout(cfg, range(52), 1048576, users)
    token_slots = users + (width == 4)
    sizes = [lay.slab_bank_bytes(i, count, token_slots=token_slots) for i, count in enumerate(stage_counts(lay))]
    # Per bank, six layers each hold 52 groups of five records per slot. The 20 recurrent
    # layers store twelve FP32 bands (six live) and 33 BF16 history pages per chip, with no F4 scratch.
    records = token_slots * 6 * 52 * 5
    assert sizes == [
        records * 32 * 704,
        records * 4 * 1088,
        users * 20 * 12 // 8 * 16384,
        (users * 20 * 33 + 7) // 8 * 384,
    ]
    bases = [64 + sum(sizes[:i]) for i in range(4)]
    bounds = validate_slab_ranges(lay, bases, token_slots=token_slots)
    assert [hi - lo for lo, hi in bounds] == sizes
    for i in (1, 2, 3):
        overlap = bases.copy()
        overlap[i] -= 64
        with expect_error(ValueError, "Overlapping"):
            validate_slab_ranges(lay, overlap, token_slots=token_slots)
    if width == 1:
        with expect_error(ValueError, "Overlapping"):
            validate_slab_ranges(lay, bases, token_slots=users + 1)
    for bad in [1, (1 << 32) - sizes[3] + 64]:
        with expect_error(ValueError, "Invalid DRAM"):
            validate_slab_ranges(lay, [*bases[:3], bad], token_slots=token_slots)


def test_export_rejects_per_bank_alias_before_table_build(expect_error, cfg):
    for rank in (0, 1):
        metadata = stages()
        metadata[1][rank]["base_addr"] = metadata[0][rank]["base_addr"] + 0x10000000
        with expect_error(ValueError, "Overlapping DRAM allocations for kvpe and index"):
            build_table(cfg, metadata, users=16, depth=1048576)


def test_bad_layout(expect_error, cfg):
    # The total number of cache rows alone cannot establish the split.
    uneven = list(cfg["layer_types"])
    uneven[3], uneven[26] = uneven[26], uneven[3]
    with expect_error(ValueError, "equal compact slab counts"):
        build_table(dict(cfg, layer_types=uneven), stages(), users=1, depth=2560)

    for key, value in (("count", 7), ("num_banks", 7), ("first_layer", 1), ("base_addr", 0), ("host_tag", 43)):
        metadata = stages()
        metadata[2][1][key] = value
        with expect_error(ValueError, "Wrong rank|Invalid DRAM base|Inconsistent stage ownership"):
            build_table(cfg, metadata, users=1, depth=2560)


@pytest.mark.parametrize(
    "rank,ranks,start,end,target,field",
    [
        (0, 1, 0, 52, 0, "gdp_state"),
        (0, 2, 0, 26, 23, "value"),
        (1, 2, 26, 52, 27, "value"),
    ],
)
def test_flash_state_verdict(tmp_path, monkeypatch, expect_error, rank, ranks, start, end, target, field, cfg):
    """Check all local fields and catch a scale error even when correlation is perfect."""
    import json
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import validation

    adapter = get_adapter("mistral_5_flash")
    monkeypatch.setattr(adapter, "load_hf_config", lambda: SimpleNamespace(**cfg))
    monkeypatch.setattr(producer, "ADAPTER", adapter)
    devices = {divmod(i, 16): i for i in range(32) if ranks == 1 or i // 16 == rank}
    monkeypatch.setattr(producer, "_read_device_map", lambda *args, **kwargs: devices)
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path))
    for name in ("PREFILL_PCC_GOLDEN_LEN", "PREFILL_KV_ERROR_BARS"):
        monkeypatch.delenv(name, raising=False)
    table = SimpleNamespace(num_configs=lambda: len(CONFIGS), config_name=CONFIGS.__getitem__)
    tokens = [5, 3, 7]
    (tmp_path / "manifest.json").write_text(json.dumps({"tokens": tokens, "chunk_size": 2560}))
    seen = []

    def decoded(layer, *_):
        seen.append(layer)
        return states[layer]

    def check():
        return producer._read_slot_kv_and_check_pcc(table, devices, 7, 3, tmp_path, rank=rank, num_ranks=ranks)

    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"token_ids": tokens[::-1]}))
    with expect_error(ValueError, "producer token IDs"):
        check()
    metadata.write_text(json.dumps({"token_ids": tokens}))
    stats = SimpleNamespace(resident={7: SimpleNamespace(real_len=3)})
    layers = list(range(start, end))
    reference = torch.arange(3).float()
    states = {}
    for i in layers:
        keys = ("key", "value", "index_key") if i in validation.FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
        states[i] = {key: reference for key in keys}
        save_file({"post." + key: reference.clone() for key in keys}, tmp_path / f"0-L{i}.safetensors")
    monkeypatch.setattr(validation, "decode_layer", decoded)
    for scale in (2, 1):
        # Scaling changes NRMSE while preserving correlation. The shared PCC minimum alone cannot catch it.
        states[target][field] = reference * scale
        seen.clear()
        if scale == 1:
            assert check() == dict.fromkeys(("key", "value", "index_key", "gdp_state", "conv_state"), 1.0)
        else:
            with expect_error(ValueError, "slot 7 failed 1 state checks"):
                check()
        assert seen == layers
        ok = producer._verify_resident_slots(table, stats, 0.99, {7: tmp_path}, rank=rank, num_ranks=ranks)
        verdict = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert ok is verdict["ok"] is (scale == 1)
        assert verdict["min_pcc"] == 1.0 and verdict["slots_checked"] == 1
        checks = verdict["kv_error_bars"]
        assert checks["layers"] == layers and checks["lengths"] == {"7": 3}
        assert len(checks["failures"]) == scale - 1
        assert sum(len(fields["7"]) for fields in checks["measured"].values()) == 116 // ranks
        assert checks["measured"][str(target)]["7"][field] == {"pcc": 1.0, "nrmse": scale - 1}
    del states[target][field]
    with expect_error(ValueError, "Unexpected Flash state fields"):
        producer._verify_resident_slots(table, stats, 0.99, {7: tmp_path}, rank=rank, num_ranks=ranks)
    devices[rank, 15] = devices[rank, 14]
    with expect_error(ValueError, "distinct chips"):
        check()
    with expect_error(ValueError, "stage-local validators"):
        validation.validation_layers(devices, 0, 3)


@pytest.mark.parametrize("length", [1, 16, 31, 32, 33, 127, 128, 129, 159, 160, 161, 639, 640, 641, 1360, 2559, 2560])
def test_migration_live_rows(length):
    """A partial record can contain a previous request. Only the live rows belong to this slot."""
    import struct

    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import BFP8_TILE_BYTES, KV_PITCH, RECORD
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    start = 19 * 2560
    expected = list(range(start, start + length, RECORD))
    records = [[bytearray(size) for _ in expected] for size in (RECORD * KV_PITCH, 4 * BFP8_TILE_BYTES)]

    def read(cid, positions):
        assert list(positions) == expected
        return [memoryview(page) for page in records[cid]]

    def mark_index(token):
        page, row = divmod(token, RECORD)
        face, r = 2 * (row // 16), row % 16
        buf = records[1][page]
        buf[face * 16 + r] = 127
        buf[64 + face * 256 + r * 16] = 64

    # The last real V and index key must survive, even when they share the padded record.
    page, row = divmod(length - 1, RECORD)
    records[0][page][row * KV_PITCH] = 0x38
    struct.pack_into("<f", records[0][page], row * KV_PITCH + 512, 1.0)
    mark_index(length - 1)
    result = decode_layer(3, length, None, read, start=start)
    assert {t.shape[0] for t in result.values()} == {length}
    assert result["value"][-1, 0] == result["index_key"][-1, 0] == 1

    if length % RECORD:
        records[0][-1][(length % RECORD) * KV_PITCH] = 0x7F
        mark_index(length)
        torch.testing.assert_close(decode_layer(3, length, None, read, start=start), result, atol=0, rtol=0)


def test_incomplete_migration_window(expect_error):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    for offset, length in ((0, 0), (-32, 1), (1, 32)):
        with expect_error(ValueError, "record-aligned"):
            decode_layer(3, length, None, None, start=offset)
    with expect_error(ValueError, "missing or malformed page"):
        decode_layer(3, 32, None, lambda cid, positions: [bytes(32 * 704)])


def test_only_live_index_and_kv_rows_are_checked(monkeypatch, expect_error):
    state, pages = worker_state(monkeypatch)
    tail = bytearray(pages[0])
    tail[704] = 0x7F  # Padding in the last transfer record must have no effect.
    reads = []

    def read(cid, layer, slot, positions):
        reads.append((slot, cid, positions[0]))
        if cid == 0 and len(positions) == 1:
            return [tail]
        return [pages[cid] for _ in positions]

    counts = count_worker_output(state, {0: 2561, 15: 1}, read)
    assert counts == {
        "key": (0, 2562),
        "value": (0, 2562),
        "index_key": (0, 2562),
        "gdp_state": (0, 2 * 40 * 64),
        "conv_state": (0, 2 * 28160),
    }
    assert (0, 0, 2560) in reads and (0, 1, 2560) in reads
    for extent in ({16: 1}, {0: 0}, {0: 1048577}):
        with expect_error(ValueError, "Invalid Flash output extent"):
            count_worker_output(state, extent, read)


@pytest.mark.parametrize("live", [{}, {15: 0}, {15: 51_201}, {14: 50_000}, {15: 50_000, 16: 1}])
def test_worker_rejects_invalid_live_prefixes(monkeypatch, live, expect_error):
    state, _ = worker_state(monkeypatch)
    state.live_prefixes = live
    with expect_error(ValueError, "live prefixes"):
        check_worker_output(1, state, SimpleNamespace(shape=(4, 4)), {15: 51_200})
