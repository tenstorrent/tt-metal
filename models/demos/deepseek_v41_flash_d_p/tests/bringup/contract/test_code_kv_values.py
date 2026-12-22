# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Decode served records after complete DJ streams. Only summary statistics leave the process."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import test_code_timing as timing
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

CHUNKS = 27


def _block8(mesh, runtime, kv, payloads):
    """Change only layer 8 on the single 66,560-wide selector invocation."""
    owner = runtime.model.blocks[8].indexer
    module = type(owner).__call__.__globals__
    choose = module["use_block_select"]
    hits = []

    def observe(obj, kv_len, t):
        block = choose(obj, kv_len, t)
        if obj is owner and kv_len == 66560:
            assert not block and obj.bsel_ok and module["two_level_fits"](t, obj.topk)
            with module["force_block_select"](True):
                block = choose(obj, kv_len, t)
            assert block
            hits.append(kv_len)
        return block

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(module, "use_block_select", observe)
        result = timing._continuous(mesh, runtime, kv, payloads, "E")
    assert module["use_block_select"] is choose and hits == [66560]
    result["layer8_block"] = hits
    return result


def _read(reader, layers):
    configs = {cfg["name"]: cfg for cfg in C.served_configs(layers)}
    for name, layer, chunks in (
        ("3_compress_kv_r1", 20, range(CHUNKS)),
        ("1_compress_kv_r2", 14, (25, 26)),
        ("0_window_kv", 14, (26,)),
        ("0_window_kv", 15, (26,)),
    ):
        cfg = configs[name]
        assert layer in cfg["layers"] and cfg["width"] == 512 and cfg["row_bytes"] == 1024
        assert cfg["rows"] * cfg["ratio"] == 32 and not cfg.get("bfp4")
        for chunk in chunks:
            # Snapshots expose physical offsets 0..127. The last cap is 128-aligned.
            end = (chunk + 1) * R.CHUNK
            assert C.served_end(end) == end and end % 128 == 0
            snapshot = cfg.get("snapshot")
            base, span = (end - 128, 128) if snapshot else (end - R.CHUNK, R.CHUNK)
            records = []
            for offset in range(0, span, 32):
                raw = reader.record(name, 0, layer, offset if snapshot else base + offset)
                assert len(raw) == cfg["record_bytes"]
                records.append(raw)
            assert not reader.replica_mismatch
            yield f"{name}:{layer}", chunk, base, np.frombuffer(b"".join(records), "<u2").reshape(len(records), -1)


def _stats(a, b, base):
    """Each row is one record. Expand the little-endian BF16 words independently of the device."""
    assert a.shape == b.shape
    x, y = ((words.astype(np.uint32) << 16).view(np.float32) for words in (a, b))
    finite = np.isfinite(x) & np.isfinite(y)
    bit_diff = np.flatnonzero((a != b).any(axis=1))
    changed = x != y  # IEEE comparison: +/- zero equal, NaNs unordered.
    records = np.flatnonzero(changed.any(axis=1))
    delta = np.abs(x[finite].astype(np.float64) - y[finite])
    return dict(
        values=x.size,
        unequal_words=int(np.count_nonzero(a != b)),
        first_bitwise_record=base + 32 * int(bit_diff[0]) if bit_diff.size else None,
        unequal_values=int(changed.sum()),
        unequal_finite=int((changed & finite).sum()),
        nonfinite=[int((~np.isfinite(z)).sum()) for z in (x, y)],
        max_abs_finite=float(delta.max()) if delta.size else None,
        records=len(a),
        unequal_records=len(records),
        first_record=base + 32 * int(records[0]) if records.size else None,
    )


@pytest.mark.skipif(not os.getenv("DS41_KV_VALUES_RAW"), reason="Dedicated DJ KV decode diagnostic")
@mesh_parametrize
def test_code_kv_values(mesh_device, monkeypatch, tmp_path):
    if mesh_device is None:
        pytest.skip("device required")
    out = Path(os.environ["DS41_KV_VALUES_RAW"])
    assert not out.exists()
    assert timing.C is C and timing.R is C.R is R and timing.settings is settings
    ids, provenance = timing._agentic_ids()
    assert (R.SP, R.TP, R.CHUNK, len(ids)) == (8, 4, 5120, 1076193)
    capacity = 204 * R.CHUNK
    assert C.R is R
    monkeypatch.setattr(R, "MAX_SEQ", capacity)
    digest = hashlib.sha256(ids[:capacity].astype("<i4").tobytes()).hexdigest()
    assert digest == "2bb825f13d7fcea71abdeab14ab1181c82739be7a4c637620e9fe941bcac463d"
    config = dict(
        ENGRAM_TABLE="resident",
        PREFILL_END="cap",
        DECODER_SKIP="decode",
        SERVING_LOAD="prefill",
        POS_DYNAMIC="on",
        COMPRESS_KV_SERVED="bf16",
        WINDOW_KV_KEEP="snapshot128",
    )
    assert {k: settings.get(k) for k in config} == config
    layers = C.served_prefix()
    assert layers == list(range(40))
    _, runtime, kv = C.build(mesh_device, layers, 2)
    runtime.set_layer_completion_sink(None)
    assert runtime._sink is runtime._d2h is None and not runtime.config.use_trace
    assert runtime.config.max_seq_len == capacity and runtime.config.num_users == 2
    assert runtime.layer_ids == layers
    model = runtime.model
    assert (
        model.serving_load == "prefill" and model.loaded_skip == "decode" and set(model.decoder) == set(range(20, 40))
    )
    assert {i: b.part for i, b in model.blocks.items()} == {**dict.fromkeys(range(20), "full"), 20: "kv"}
    assert model.engram and all(rows.mode == "resident" for rows in model.engram.values())
    payloads = [R.server_payload(ids[a : a + R.CHUNK], a, a + R.CHUNK) for a in range(0, CHUNKS * R.CHUNK, R.CHUNK)]
    raw = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        agentic=provenance,
        prefix_sha256=digest,
        stream_sha256=hashlib.sha256(ids[: CHUNKS * R.CHUNK].astype("<i4").tobytes()).hexdigest(),
        chunks=CHUNKS,
        settings=config,
        chunk_size=R.CHUNK,
        max_seq_len=capacity,
        num_users=2,
        trace=False,
        warmup_chunks=10,
        layer_ids=layers,
        variants={},
    )
    reader = None
    for policy in ("default", "block8"):
        first = {}
        pair = raw["variants"][policy] = dict(runs=[], comparisons={})
        for repeat in (1, 2):
            print(f"[kv-values] {policy} {repeat}", flush=True)
            run = (
                timing._continuous(mesh_device, runtime, kv, payloads, "E")
                if policy == "default"
                else _block8(mesh_device, runtime, kv, payloads)
            )
            pair["runs"].append(run)
            if reader is None:
                table = C.export_table(runtime, kv, mesh_device, str(tmp_path / "kv.pb"), 40)
                reader = C.TableReader(table, C.device_map(mesh_device, str(tmp_path / "devices.json")))
            count = 0
            for key, chunk, base, words in _read(reader, layers):
                count += len(words)
                if repeat == 1:
                    first[key, chunk] = words
                else:
                    stats = _stats(first.pop((key, chunk)), words, base)
                    pair["comparisons"].setdefault(key, {})[chunk] = stats
                    print(f"[kv-values] {policy} {key} {chunk} {stats}", flush=True)
            assert count == 4648 and (repeat == 1 or not first)
            run["records_read"] = count
            temp = out.with_suffix(".part")
            temp.write_text(json.dumps(raw, allow_nan=False))
            temp.replace(out)
