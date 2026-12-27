# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from time import perf_counter

import pytest

import ttnn
from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.audit_export import audit_table, exported_nodes
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import CONFIGS, KvLayout
from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import STAGE_COUNTS, build_table, validate_slab_ranges


def stages():
    def stage(i, rank, count):
        return dict(
            rank=rank,
            first_layer=rank * count,
            count=count,
            host_tag=42,
            num_banks=8,
            # Leave room for a full 1M × 16 allocation and the F4 scratch slot.
            base_addr=(1, 4, 5, 6)[i] * 0x10000000 + rank * 0x08000000,
            fnids=[[ttnn.FabricNodeId(ttnn.MeshId(rank), 4 * r + c) for c in range(4)] for r in range(4)],
        )

    return [[stage(i, r, n) for r in range(2)] for i, n in enumerate((6, 6, 20, 20))]


def test_shared_cache_contract():
    """Two 32-token caches and the K3.1 single-window recurrent tables."""
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    layout = KvLayout(cfg, (4, 4), range(52), 2560, 1048576, 16)
    assert [layout.record_bytes(i) for i in range(4)] == [32 * 704, 4 * 1088, 16384, 384]
    assert [layout.tokens(i) for i in range(4)] == [32, 32, 352, 64]
    assert [layout.extent(i) for i in range(4)] == [1048576] * 2 + [28160, 28160]
    assert [layout.segments(i) for i in (2, 3)] == [80, 440]


def test_table(tmp_path):
    verify_table(tmp_path, users=2, depth=2560 + 32)


def verify_table(tmp_path, *, users, depth, width=1):
    start = perf_counter()
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    metadata = stages()
    lay = KvLayout(cfg, (4, 4), range(52), 2560, depth, users)
    # Pack disjoint slabs from their real pitches and account for the F4 scratch slot.
    for rank in range(2):
        base = (64 + rank) << 20
        for cid, count in enumerate(STAGE_COUNTS):
            metadata[cid][rank]["base_addr"] = base
            base += lay.slab_bank_bytes(cid, count, token_slots=users + (width == 4))
    table = build_table(cfg, metadata, users=users, depth=depth)
    built = perf_counter()
    path = serialize_prebuilt_kv_chunk_table(table=table, path=str(tmp_path / "table.pb"))
    encoded = perf_counter()
    entries = table.total_entries()
    del table
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    print(
        f"Flash table entries={entries} bytes={Path(path).stat().st_size} build={built-start:.3f} encode={encoded-built:.3f} decode={perf_counter()-encoded:.3f}"
    )
    assert table.total_entries() == entries
    nodes = [[(int(fid.mesh_id), int(fid.chip_id)) for row in stage["fnids"] for fid in row] for stage in metadata[0]]
    bases = [[slabs[rank]["base_addr"] for slabs in metadata] for rank in (0, 1)]
    report = audit_table(table, lay, nodes, bases=bases, forward_chunks=width)
    assert len(report) == 8
    for rank in (0, 1):
        assert [r["entries"] for r in report if r["rank"] == rank] == [
            users * count * lay.segments(cid) for cid, count in enumerate(STAGE_COUNTS)
        ]
    return report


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


def test_export_rejects_foreign_stage_or_base(expect_error):
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    metadata = stages()
    lay = KvLayout(cfg, (4, 4), range(52), 2560, 2560, 1)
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
def test_allocation_and_capacity_agree(users, width, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import state_bytes_by_kind

    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    lay = KvLayout(cfg, (4, 4), range(52), 2560, 1048576, users)
    token_slots = users + (width == 4)
    sizes = [lay.slab_bank_bytes(i, count, token_slots=token_slots) for i, count in enumerate(STAGE_COUNTS)]
    costs = state_bytes_by_kind(users=users, forward_chunks=width)
    assert sizes[2:] == [costs["kda_recurrent"], costs["kda_convolution"]]
    assert sizes[:2] == [costs[k] // users * token_slots for k in ("kvpe", "index")]
    assert sum(sizes) == sum(costs.values())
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


def test_export_rejects_per_bank_alias_before_table_build(expect_error):
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    for rank in (0, 1):
        metadata = stages()
        metadata[1][rank]["base_addr"] = metadata[0][rank]["base_addr"] + 0x10000000
        with expect_error(ValueError, "Overlapping DRAM allocations for kvpe and index"):
            build_table(cfg, metadata, users=16, depth=1048576)


def test_bad_layout(expect_error):
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    for key, value in (("count", 7), ("num_banks", 7), ("first_layer", 1), ("base_addr", 0), ("host_tag", 43)):
        metadata = stages()
        metadata[2][1][key] = value
        with expect_error(ValueError, "Wrong rank|Invalid DRAM base|Inconsistent stage ownership"):
            build_table(cfg, metadata, users=1, depth=2560)


def test_blaze_preflight_rejects_local_storage_and_stale_inputs(tmp_path, expect_error):
    import json

    from models.demos.nemochonk_flash_422b_a24b_preview.reference.golden import fingerprint
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.retokenize_prompt import token_hash
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE, STORED_PROFILE
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.validation import check_blaze_inputs

    def check(n=3, accuracy=True, destination="/ci/prefill_summaries"):
        return check_blaze_inputs(destination, tmp_path, n, accuracy=accuracy, checkpoint=tmp_path)

    for path in ("prefill_summaries", "/tmp/ci", "/dev/shm/ci", "/run/ci", "/var/tmp/ci", "/ci/../tmp/ci"):
        with expect_error(ValueError, "absolute shared path"):
            check(destination=path)

    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 8}))
    for name in ("tokenizer.json", "consolidated.safetensors.index.json"):
        (tmp_path / name).write_text("{}")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"token_ids": [3, 4, 8]}))
    assert check(2, accuracy=False)["token_ids_sha256"] == token_hash([3, 4])
    with expect_error(ValueError, "Invalid Flash token"):
        check(accuracy=False)
    tokens = [3, 4, 5]
    metadata.write_text(json.dumps({"token_ids": tokens}))
    with expect_error(ValueError, "requires 4 tokens"):
        check(4, accuracy=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"tokens": [5, 4, 3]}))
    with expect_error(ValueError, "producer token IDs"):
        check()
    manifest.write_text(json.dumps({"tokens": tokens}))
    with expect_error(ValueError, "requested prefix"):
        check(2)
    inputs = check(accuracy=False)["inputs"]
    records = {}
    for i in range(52):
        path = tmp_path / f"0-L{i}.safetensors"
        path.write_bytes(bytes([i]))
        records[path.stem] = fingerprint(path)
    raw = dict(tokens=tokens, inputs=inputs, chunk_size=CHUNK, profile=ORIGINAL_PROFILE, records=records)
    manifest.write_text(json.dumps(dict(raw, profile=STORED_PROFILE)))
    with expect_error(ValueError, "original checkpoint"):
        check()
    manifest.write_text(json.dumps(raw))
    assert check() == dict(
        tokens=3, token_ids_sha256=token_hash(tokens), inputs=inputs, manifest_sha256=fingerprint(manifest)
    )
    path.write_bytes(b"stale")
    with expect_error(ValueError, "Record hash mismatch for 0-L51"):
        check()
    (tmp_path / "tokenizer.json").write_text('{"changed": true}')
    with expect_error(ValueError, "checkpoint inputs differ"):
        check()


def test_producer_scores_every_layer_and_rejects_mismatched_tokens(tmp_path, monkeypatch, expect_error):
    import json
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from models.demos.nemochonk_flash_422b_a24b_preview.tt import validation

    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    table = SimpleNamespace(num_configs=lambda: len(CONFIGS), config_name=CONFIGS.__getitem__)
    device_map = {divmod(i, 16): i for i in range(32)}
    args = dict(
        table=table, device_map=device_map, slot_id=7, real_len=3, trace_dir=tmp_path, read_chunks=None, config=cfg
    )
    (tmp_path / "manifest.json").write_text(json.dumps({"tokens": [7, 5, 4], "chunk_size": 2560}))
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"token_ids": [4, 5, 7]}))
    with expect_error(ValueError, "producer token IDs"):
        validation.check_slot(**args)
    metadata.write_text(json.dumps({"token_ids": [7, 5, 4]}))
    seen = []
    expected = torch.arange(3).float()
    for i in range(52):
        save_file({"post.key": expected}, tmp_path / f"0-L{i}.safetensors")

    def decoded(layer, length, geo, read):
        seen.append(layer)
        return {"key": expected * (2 if layer == 0 else 1)}

    monkeypatch.setattr(validation, "decode_layer", decoded)
    with expect_error(ValueError, "slot 7 failed 1 state checks"):
        validation.check_slot(**args)
    assert seen == list(range(52))
    monkeypatch.setattr(validation, "decode_layer", lambda *_: {"key": expected})
    assert validation.check_slot(**args) == {"key": 1.0}
    # Layer zero's error must be caught on the first stage. Rank one
    # must only access the 26 layers local to its own mesh.
    monkeypatch.setattr(validation, "decode_layer", decoded)
    seen.clear()
    args.update(num_ranks=2, rank=0, device_map={k: v for k, v in device_map.items() if k[0] == 0})
    with expect_error(ValueError, "failed 1 state checks"):
        validation.check_slot(**args)
    assert seen == list(range(26))
    args.update(rank=1, device_map={k: v for k, v in device_map.items() if k[0] == 1})
    assert validation.check_slot(**args) == {"key": 1.0}
    assert seen == list(range(52))
    args["device_map"][(1, 15)] = args["device_map"][(1, 14)]
    with expect_error(ValueError, "16 distinct chips"):
        validation.check_slot(**args)
    with expect_error(ValueError, "stage-local validators"):
        validation.validation_layers(device_map, 0, 3)


@pytest.mark.parametrize("rank", (0, 1))
def test_flash_verdict_keeps_all_local_metrics_on_nrmse_failure(tmp_path, monkeypatch, expect_error, rank):
    import json
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import validation

    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    adapter = SimpleNamespace(name="mistral_5_flash", load_hf_config=lambda: SimpleNamespace(**cfg))
    monkeypatch.setattr(producer, "ADAPTER", adapter)
    devices = {(rank, i): rank * 16 + i for i in range(16)}
    monkeypatch.setattr(producer, "_read_device_map", lambda *args, **kwargs: devices)
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path))
    for name in ("PREFILL_PCC_GOLDEN_LEN", "PREFILL_KV_ERROR_BARS"):
        monkeypatch.delenv(name, raising=False)
    table = SimpleNamespace(num_configs=lambda: len(CONFIGS), config_name=CONFIGS.__getitem__)
    tokens = [5, 3, 7]
    (tmp_path / "manifest.json").write_text(json.dumps({"tokens": tokens, "chunk_size": 2560}))
    (tmp_path / "metadata.json").write_text(json.dumps({"token_ids": tokens}))
    stats = SimpleNamespace(resident={7: SimpleNamespace(real_len=3)})
    layers = list(range(rank * 26, rank * 26 + 26))
    reference = torch.arange(3).float()
    states = {}
    for i in layers:
        keys = ("key", "value", "index_key") if i in validation.FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
        states[i] = {key: reference for key in keys}
        save_file({"post." + key: reference.clone() for key in keys}, tmp_path / f"0-L{i}.safetensors")
    monkeypatch.setattr(validation, "decode_layer", lambda i, *args: states[i])
    target = (23, 27)[rank]
    for scale in (2, 1):
        # Scaling changes NRMSE while preserving correlation. The shared PCC minimum alone cannot catch it.
        states[target]["value"] = reference * scale
        ok = producer._verify_resident_slots(table, stats, 0.99, {7: tmp_path}, rank=rank, num_ranks=2)
        verdict = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert ok is verdict["ok"] is (scale == 1)
        assert verdict["min_pcc"] == 1.0 and verdict["slots_checked"] == 1
        checks = verdict["kv_error_bars"]
        assert checks["layers"] == layers and checks["lengths"] == {"7": 3}
        assert len(checks["failures"]) == scale - 1
        assert sum(len(fields["7"]) for fields in checks["measured"].values()) == 58
        assert checks["measured"][str(target)]["7"]["value"] == {"pcc": 1.0, "nrmse": scale - 1}
    del states[target]["value"]
    with expect_error(ValueError, "Unexpected Flash state fields"):
        producer._verify_resident_slots(table, stats, 0.99, {7: tmp_path}, rank=rank, num_ranks=2)


@pytest.mark.parametrize("length", [1, 16, 31, 32, 33, 127, 128, 129, 159, 160, 161, 639, 640, 641, 1360, 2559, 2560])
def test_migration_padding_window(length, expect_error):
    """Read exactly through the next migration boundary, even across TP and SP stripes."""
    import struct

    from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import BFP8_TILE_BYTES, KV_PITCH, RECORD
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.validation import decode_layer

    start = 19 * 2560
    stop = start + ((length + 127) // 128) * 128
    expected = list(range(start, stop, 32))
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

    if length % 128:
        # The first and last padding rows may belong to different chips.
        for token in {length, len(expected) * RECORD - 1}:
            page, row = divmod(token, RECORD)
            for field in (0, 256, 512, 528, KV_PITCH - 1):
                offset = row * KV_PITCH + field
                records[0][page][offset] = 1
                with expect_error(ValueError, "Nonzero Flash KV padding"):
                    decode_layer(3, length, None, read, start=start)
                records[0][page][offset] = 0
            previous = records[1][page][:]
            mark_index(token)
            with expect_error(ValueError, "Nonzero Flash index padding"):
                decode_layer(3, length, None, read, start=start)
            records[1][page] = previous


def test_incomplete_migration_window(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.validation import decode_layer

    for offset, length in ((0, 0), (-32, 1), (1, 32)):
        with expect_error(ValueError, "record-aligned"):
            decode_layer(3, length, None, None, start=offset)
    with expect_error(ValueError, "missing or malformed page"):
        decode_layer(3, 32, None, lambda cid, positions: [bytes(32 * 704)])
