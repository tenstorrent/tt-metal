# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Opt-in plain top-k repeatability and targeted block-selector controls."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import test_code_locate as locate
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import test_code_timing as timing
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

LAYERS = (2, 8, 14)
TARGETS = (66560, 148480, 230400)
WIDTH = TARGETS[0]
SHORT = 65536


def _sha(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def _diff(a, b, mask=None):
    # Chip ordinal then local query row, not assumed to be prompt order.
    def mismatches(x, y):
        counts = (x != y).sum(axis=-1)
        if mask is not None:
            counts = np.where(mask, counts, 0)
        return dict(rows=int(np.count_nonzero(counts)), counts=counts.tolist())

    return dict(exact=mismatches(a, b), sorted=mismatches(np.sort(a), np.sort(b)))


def _audit(scores, ids, length):
    """Check the selected score multiset independently of tie breaking."""
    values = scores[:, :length]
    best = np.partition(values, -512, axis=1)[:, -512:]
    selected = np.take_along_axis(values, ids.clip(0, length - 1), axis=1)
    invalid = (ids >= length).any(axis=1)
    duplicate = (np.diff(np.sort(ids), axis=1) == 0).any(axis=1)
    wrong = (np.sort(selected) != np.sort(best)).any(axis=1)
    return [int(invalid.sum()), int(duplicate.sum()), int(wrong.sum())]


def _capture(ix, original, logits, chosen, directory, previous):
    # Leave the native output alive and consume the exact same live logits
    # on the same queue. The unwritten tail past WIDTH is never scored.
    assert ix.local and ix.topk == 512
    inputs = {"original": chosen}
    for name, length in (("repeat1", WIDTH), ("repeat2", WIDTH), ("short1", SHORT), ("short2", SHORT)):
        inputs[name] = original(logits, length, None)
    arrays = {}
    for name, out in inputs.items():
        shards = ttnn.get_device_tensors(out)
        assert len(shards) == 32
        arrays[name] = np.stack(
            [ttnn.to_torch(d).reshape(160, 512).to(torch.int64).numpy().astype(np.uint32) for d in shards]
        )
        if out is not chosen:
            ttnn.deallocate(out)
    directory.mkdir(mode=0o700)
    for name, ids in arrays.items():
        np.save(directory / f"{name}.npy", ids)
        np.save(directory / f"{name}-sorted.npy", np.sort(ids))
    refs = arrays["original"]
    checks = {key: _diff(refs, arrays[key]) for key in ("repeat1", "repeat2")}
    checks["short_repeat"] = _diff(arrays["short1"], arrays["short2"])
    if previous is not None:
        checks["prior_pass"] = _diff(refs, np.load(previous / "original.npy"))
    digests = []
    oracle = {}
    shared = []
    for chip, d in enumerate(ttnn.get_device_tensors(logits)):
        # A compact copy avoids retaining a whole physical 522240-column
        # allocation. Keep actual BF16 bits locally, never in the report.
        scores = ttnn.to_torch(d).reshape(160, -1)[:, :WIDTH].contiguous()
        assert scores.dtype == torch.bfloat16
        bits = scores.view(torch.int16).numpy()
        np.save(directory / f"scores-{chip}.npy", bits)
        digests.append([_sha(row) for row in bits])
        values = scores.float().numpy()
        shared.append(np.isneginf(values[:, SHORT:]).all(axis=1))
        for name in ("original", "short1"):
            oracle.setdefault(name, []).append(_audit(values, arrays[name][chip], SHORT if name == "short1" else WIDTH))
    mask = np.stack(shared)
    assert mask.shape == (32, 160)
    checks["shared_prefix"] = _diff(refs, arrays["short1"], mask)
    return dict(
        score_sha256=digests,
        ids_sha256={k: _sha(v) for k, v in arrays.items()},
        comparisons=checks,
        masked_tail=mask.tolist(),
        matched_queries=int(mask.sum()),
        invalid_duplicate_wrong_scores=oracle,
    )


def _sample(reader, layers):
    data = {}
    for cfg in C.served_configs(layers):
        snap = cfg.get("snapshot")
        for layer in cfg["layers"]:
            if (snap and layer >= 20) or layer in cfg.get("of", {}):
                continue
            positions = range(0, 128, 32) if snap else (25 * 5120, 26 * 5120 - 32, 26 * 5120, 27 * 5120 - 32)
            pages = data[f"{cfg['name']}:{layer}"] = {}
            for pos in positions:
                blob = reader.record(cfg["name"], 0, layer, pos)
                assert len(blob) == cfg["record_bytes"]
                pages[str(pos)] = hashlib.sha256(blob).hexdigest()
    assert not reader.replica_mismatch and len(data) == 28 and sum(map(len, data.values())) == 112
    return data


def _targeted(mesh, runtime, kv, payloads, targets):
    ix = {id(runtime.model.blocks[i].indexer): i for i in LAYERS}
    modules = [type(runtime.model.blocks[i].indexer).__call__.__globals__ for i in LAYERS]
    assert len(ix) == 3 and all(m is modules[0] for m in modules)
    module = modules[0]
    choose = module["use_block_select"]
    calls = {i: [] for i in LAYERS}

    def observe(obj, kv_len, t):
        layer = ix[id(obj)]
        block = choose(obj, kv_len, t)
        if layer in targets and kv_len in TARGETS:
            assert not block and obj.bsel_ok and module["two_level_fits"](t, obj.topk)
            with module["force_block_select"](True):
                block = choose(obj, kv_len, t)
            assert block
        calls[layer].append((kv_len, t, block))
        return block

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(module, "use_block_select", observe)
        result = timing._continuous(mesh, runtime, kv, payloads, "E")
    assert module["use_block_select"] is choose
    for layer, rows in calls.items():
        assert len(rows) == 214 and rows[:10] == rows[10:20]
        expected = ([25, 57, 89] if layer in targets else []) + list(range(102, 204))
        assert [i for i, (_, _, b) in enumerate(rows[10:]) if b] == expected
    result["selector_calls"] = calls
    return result


@pytest.mark.skipif(not os.getenv("DS41_SELECTOR_RAW"), reason="Dedicated DJ selector diagnostic")
@mesh_parametrize
def test_code_selector(mesh_device, monkeypatch, tmp_path):
    if mesh_device is None:
        pytest.skip("device required")
    out = Path(os.environ["DS41_SELECTOR_RAW"])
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
    local = Path(os.environ["DS41_SELECTOR_LOCAL"])
    local.mkdir(mode=0o700)
    raw["probes"] = {}

    def save():
        temp = out.with_suffix(".part")
        temp.write_text(json.dumps(raw))
        temp.replace(out)

    variants = raw["variants"]
    for policy in ("control", "instrumented"):
        for repeat in (1, 2):
            label = f"{policy}_{repeat}"
            print(f"[selector] {label}", flush=True)
            with pytest.MonkeyPatch.context() as patch:
                if policy == "instrumented":
                    captured = raw["probes"][label] = {}
                    for layer in LAYERS:
                        ix = model.blocks[layer].indexer
                        original = ix.topk_of

                        def probe(logits, kv_len, bsel_t=None, *, ix=ix, layer=layer, original=original):
                            chosen = original(logits, kv_len, bsel_t)
                            if kv_len == WIDTH:
                                assert bsel_t is None and layer not in captured
                                folder = local / f"{label}-{layer}"
                                previous = local / f"{policy}_1-{layer}" if repeat == 2 else None
                                captured[layer] = _capture(ix, original, logits, chosen, folder, previous)
                                save()
                                print(
                                    f"[selector] {label} L{layer} changed query counts",
                                    {k: v["sorted"]["rows"] for k, v in captured[layer]["comparisons"].items()},
                                    flush=True,
                                )
                            return chosen

                        patch.setattr(ix, "topk_of", probe)
                result = variants[label] = timing._continuous(mesh_device, runtime, kv, payloads[:27], "E")
                if policy == "instrumented":
                    assert set(captured) == set(LAYERS)
            save()
            if reader is None:
                table = C.export_table(runtime, kv, mesh_device, str(tmp_path / "kv.pb"), 40)
                reader = C.TableReader(table, C.device_map(mesh_device, str(tmp_path / "devices.json")))
            pages = result["records"] = _sample(reader, layers)
            if repeat == 2:
                first = variants[f"{policy}_1"]["records"]
                changed = result["changed_112"] = [
                    f"{k}@{p}" for k, v in pages.items() for p, h in v.items() if first[k][p] != h
                ]
                print(f"[selector] {label} changed {len(changed)}/112", flush=True)
            save()

    for policy, targets in (("layer8", (8,)), ("all", LAYERS)):
        for repeat in (1, 2):
            label = f"{policy}_{repeat}"
            print(f"[selector] {label}", flush=True)
            result = variants[label] = _targeted(mesh_device, runtime, kv, payloads, targets)
            save()
            start = perf_counter_ns()
            result["records"] = timing._records(reader, layers)
            save()
            boundaries = result["boundaries"] = locate._boundaries(reader, layers)
            save()
            assert timing._records(reader, layers) == result["records"]
            assert all(pages[p] == h for k, pages in boundaries.items() for p, h in result["records"][k].items())
            result["read_ns"] = perf_counter_ns() - start
            if repeat == 2:
                diff = result["vs_repeat1"] = locate._compare(variants[f"{policy}_1"], result)
                print(
                    f"[selector] {label} changed {len(diff['changed_104'])}/104, history {diff['history']}", flush=True
                )
            save()
        if not diff["changed_104"] and not diff["history"]:
            break
