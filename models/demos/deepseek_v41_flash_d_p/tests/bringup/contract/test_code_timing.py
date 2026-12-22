# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic only. Continuous PL.10 coding prompt, without host or D2H acknowledgements."""

import hashlib
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.common.bringup.testing.profile import cache_entries
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract.component_clock import PROBES, ComponentClock
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings


def _agentic_ids():
    default = Path(os.environ["BRINGUP_ART"]) / "deepseek_v41_flash_d_p/input/texts/agentic_cc.json"
    path = Path(os.getenv("DS41_AGENTIC_IDS", default))
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert digest == "37ed90880765d117bb9878b8bfc21b3fddbd4a5a97dbc20d835f1a60d934a4da"
    ids = json.loads(blob)["token_ids"]
    token_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert token_hash == "bffdee742ae2d1dffe91f6fde8388d87fc2d47c0cbbbff48a9e4d82d90340eaa"
    return np.asarray(ids), dict(source=path.name, sha256=digest, token_hash=token_hash, token_count=len(ids))


def _records(reader, layers):
    """Match the DJ repeatability reproducer. Report sampled drift without treating it as a timing failure."""
    data = {}
    for cfg in C.served_configs(layers):
        snap = cfg.get("snapshot")
        for layer in cfg["layers"]:
            if (snap and layer >= 20) or layer in cfg.get("of", {}):
                continue
            key = f"{cfg['name']}:{layer}"
            data[key] = {}
            for pos in range(0, 128, 32) if snap else (0, R.MAX_SEQ // 2, R.MAX_SEQ - 32):
                blob = reader.record(cfg["name"], 0, layer, pos)
                assert len(blob) == cfg["record_bytes"]
                data[key][str(pos)] = hashlib.sha256(blob).hexdigest()
    assert not reader.replica_mismatch and len(data) == 28 and sum(map(len, data.values())) == 104
    return data


def _continuous(mesh, runtime, kv, payloads, mode):
    group = 3 if mode == "E" else 1
    clock = ComponentClock(mesh, runtime.model) if mode == "profile" else None
    ttnn.synchronize_device(mesh)
    stage = perf_counter_ns()
    staged = [] if mode == "B" else [C.payload_tensor(mesh, v) for v in payloads]
    ttnn.synchronize_device(mesh)
    staging_ns = perf_counter_ns() - stage if staged else 0

    def run(count, offset):
        samples = []
        for i in range(0, count, group):
            n = min(group, count - i)
            uploaded, returned = [], []
            mark = clock is not None and offset != 0 and i in PROBES
            with clock.measure(i) if mark else nullcontext():
                submit = perf_counter_ns()
                for j in range(i, i + n):
                    a, b = j * R.CHUNK, (j + 1) * R.CHUNK
                    inp = staged[j] if staged else C.payload_tensor(mesh, payloads[j])
                    if not staged:
                        uploaded.append(perf_counter_ns())
                    runtime.prefill_chunk(
                        inp,
                        kv,
                        slot_id=0,
                        actual_start=a,
                        actual_end=b,
                        request_id=offset + j,
                        last=False,
                        global_write_start=a,
                    )
                    returned.append(perf_counter_ns())
            ttnn.synchronize_device(mesh)
            end = perf_counter_ns()
            samples.append(
                dict(
                    start=i * R.CHUNK, count=n, submit_ns=submit, upload_end_ns=uploaded, return_ns=returned, end_ns=end
                )
            )
            if clock is not None:
                clock.waits()
            if (i + n) % 48 == 0 or i + n == count:
                print(f"[DJ] {mode} {i+n}/{count}", flush=True)
        return samples

    try:
        warm = run(10, 0)
        before = cache_entries(mesh)
        samples = run(len(payloads), 10)
        after = cache_entries(mesh)
        return dict(
            slot=0,
            group=group,
            sink=False,
            prestaged=bool(staged),
            staging_ns=staging_ns,
            warmup=warm,
            samples=samples,
            cache_entries=[before, after],
            components=clock.read() if clock else None,
        )
    finally:
        for tensor in staged:
            ttnn.deallocate(tensor)


def test_code_capacity(monkeypatch):
    """Exercise the pytest import path and real adapter up to the model load without opening a device."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import component_clock as clock
    from models.demos.deepseek_v41_flash_d_p.tt import model
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter

    assert C.R is R and ComponentClock is clock.ComponentClock
    assert settings is model.settings is clock.settings
    assert model.history_gather is clock.history_gather
    assert model.single_gather is clock.single_gather
    monkeypatch.setattr(R, "MAX_SEQ", 204 * R.CHUNK)
    mesh = SimpleNamespace(shape=(8, 4))

    class LoadBoundary(Exception):
        pass

    with patch.dict(os.environ), patch.object(adapter, "load_model", side_effect=LoadBoundary) as load:
        try:
            C.build(mesh, C.served_prefix(), 2)
        except LoadBoundary:
            pass
        load.assert_called_once()
        assert load.call_args.args == (mesh, list(range(40)))
        assert load.call_args.kwargs["max_seq"] == int(os.environ["PREFILL_MAX_SEQ_LEN"]) == 1044480
        assert load.call_args.kwargs["chunk"] == 5120


@mesh_parametrize
def test_code_timing(mesh_device, monkeypatch, tmp_path):
    if mesh_device is None or "DS41_PROBE_RAW" not in os.environ:
        pytest.skip("Dedicated eager DJ diagnostic")
    out = Path(os.environ["DS41_PROBE_RAW"])
    assert not out.exists()
    ids, provenance = _agentic_ids()
    assert (R.SP, R.TP, R.CHUNK, len(ids)) == (8, 4, 5120, 1076193)
    capacity = 204 * R.CHUNK
    assert C.R is R
    monkeypatch.setattr(R, "MAX_SEQ", capacity)
    digest = hashlib.sha256(ids[:capacity].astype("<i4").tobytes()).hexdigest()
    assert digest == "2bb825f13d7fcea71abdeab14ab1181c82739be7a4c637620e9fe941bcac463d"
    config = dict(
        ENGRAM_TABLE="resident", PREFILL_END="cap", DECODER_SKIP="decode", SERVING_LOAD="prefill", POS_DYNAMIC="on"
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
    payloads = [R.server_payload(ids[a : a + R.CHUNK], a, a + R.CHUNK) for a in range(0, capacity, R.CHUNK)]
    raw = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        agentic=provenance,
        prefix_sha256=digest,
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
    for mode in ("precondition", "B", "C", "E", "profile"):
        result = raw["variants"][mode] = _continuous(mesh_device, runtime, kv, payloads, mode)
        if reader is None:
            table = C.export_table(runtime, kv, mesh_device, str(tmp_path / "kv.pb"), 40)
            reader = C.TableReader(table, C.device_map(mesh_device, str(tmp_path / "devices.json")))
        records = result["records"] = _records(reader, layers)
        base = raw["variants"]["precondition"]["records"]
        changed = result["changed_vs_precondition"] = [
            f"{k}@{p}" for k in records for p in records[k] if records[k][p] != base[k][p]
        ]
        print(f"[DJ] {mode} {len(changed)}/104 sampled records changed vs precondition", flush=True)
        temp = out.with_suffix(".part")
        temp.write_text(json.dumps(raw))
        temp.replace(out)
