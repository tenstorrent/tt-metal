# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Opt-in DJ served-record repeatability diagnostic. No reads during the prompt."""

import hashlib
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import test_code_timing as timing
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings


def _pass(mesh, runtime, kv, payloads, policy):
    # The batch loader can retain classes from a previous import. Patch the
    # actual single-request indexers' call globals, then restore on every exit.
    owners = {id(runtime.model.blocks[i].indexer): i for i in (2, 8, 14)}
    globals_ = [type(runtime.model.blocks[i].indexer).__call__.__globals__ for i in (2, 8, 14)]
    assert len(owners) == 3 and all(g is globals_[0] for g in globals_)
    module = globals_[0]
    choose = module["use_block_select"]
    force = module["force_block_select"]
    calls = {i: [] for i in owners.values()}

    def observe(ix, kv_len, t):
        layer = owners[id(ix)]
        block = choose(ix, kv_len, t)
        if policy == "plain14" and layer == 14:
            block = False
        calls[layer].append((kv_len, t, block))
        return block

    with pytest.MonkeyPatch.context() as patch, force(False) if policy == "plain" else nullcontext():
        patch.setitem(module, "use_block_select", observe)
        result = timing._continuous(mesh, runtime, kv, payloads, "E")

    assert module["use_block_select"] is choose
    for layer, rows in calls.items():
        assert len(rows) == 214
        assert rows[:10] == rows[10:20]
        expect_block = policy == "default" or (policy == "plain14" and layer != 14)
        assert [i for i, (_, _, block) in enumerate(rows[10:]) if block] == (
            list(range(102, 204)) if expect_block else []
        )
    result["selector_calls"] = calls
    return result


def _boundaries(reader, layers):
    """Two 32-token records per owner per chunk. Read after the final E fence."""
    out = {}
    for cfg in C.served_configs(layers):
        if cfg.get("snapshot"):
            continue
        for layer in cfg["layers"]:
            if layer in cfg.get("of", {}):
                continue
            records = out[f"{cfg['name']}:{layer}"] = {}
            for start in range(0, R.MAX_SEQ, R.CHUNK):
                for pos in (start, start + R.CHUNK - 32):
                    data = reader.record(cfg["name"], 0, layer, pos)
                    assert len(data) == cfg["record_bytes"]
                    records[str(pos)] = hashlib.sha256(data).hexdigest()
    assert not reader.replica_mismatch and len(out) == 8 and all(len(v) == 408 for v in out.values())
    return out


def _compare(before, after):
    changed = [
        f"{k}@{p}" for k, pages in before["records"].items() for p, h in pages.items() if after["records"][k][p] != h
    ]
    history = {}
    for k, pages in before["boundaries"].items():
        positions = [int(p) for p, h in pages.items() if after["boundaries"][k][p] != h]
        if positions:
            history[k] = dict(count=len(positions), first=min(positions), chunk=min(positions) // R.CHUNK)
    return dict(changed_104=changed, history=history)


@pytest.mark.skipif(not os.getenv("DS41_LOCATE_RAW"), reason="Dedicated DJ selector diagnostic")
@mesh_parametrize
def test_code_locate(mesh_device, monkeypatch, tmp_path):
    if mesh_device is None:
        pytest.skip("device required")
    out = Path(os.environ["DS41_LOCATE_RAW"])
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

    def save():
        temp = out.with_suffix(".part")
        temp.write_text(json.dumps(raw))
        temp.replace(out)

    policies = ["default", "plain"]
    if os.environ.get("DS41_LOCATE_LAYER14") == "1":
        policies.append("plain14")
    variants = raw["variants"]
    for policy in policies:
        for repeat in (1, 2):
            label = f"{policy}_{repeat}"
            print(f"[locate] {label}", flush=True)
            result = variants[label] = _pass(mesh_device, runtime, kv, payloads, policy)
            save()
            read_start = perf_counter_ns()
            if reader is None:
                table = C.export_table(runtime, kv, mesh_device, str(tmp_path / "kv.pb"), 40)
                reader = C.TableReader(table, C.device_map(mesh_device, str(tmp_path / "devices.json")))
            records = result["records"] = timing._records(reader, layers)
            save()
            boundaries = result["boundaries"] = _boundaries(reader, layers)
            save()
            repeat_read = timing._records(reader, layers)
            assert repeat_read == records, f"{label} same-pass read instability"
            assert all(pages[p] == h for k, pages in boundaries.items() for p, h in records[k].items())
            result["read_ns"] = perf_counter_ns() - read_start
            if repeat == 2:
                diff = result["vs_repeat1"] = _compare(variants[f"{policy}_1"], result)
                print(f"[locate] {label} changed {len(diff['changed_104'])}/104, history {diff['history']}", flush=True)
            save()
