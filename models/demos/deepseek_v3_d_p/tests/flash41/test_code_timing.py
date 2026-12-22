# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Single-load, no-ACK diagnostic for continuous agentic_cc prefill on Flash SC1."""

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.common.prefill.input_staging import chunk_record_words, device_record
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK
from models.demos.deepseek_v3_d_p.tests.flash41.metrics import PROBE_CHUNKS, PROBE_COUNT, WARMUP_CHUNKS
from models.demos.deepseek_v3_d_p.tests.flash41.records import RecordReader
from models.demos.deepseek_v3_d_p.tests.flash41.test_flash41_sc1 import _prepare
from models.demos.deepseek_v3_d_p.tests.flash41.test_flash41_sc1 import pytestmark as sc1_marks
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids

CAPACITY = 1049600
COUNT = PROBE_COUNT * CHUNK
DIGEST = "2bb825f13d7fcea71abdeab14ab1181c82739be7a4c637620e9fe941bcac463d"
DEFAULT = 128000


def _stage(mesh, runtime, ids):
    # Hold all sources from before capture through trace release. A transient
    # device allocation after capture can alias the replay's working storage.
    payloads = []
    for a in range(0, COUNT, CHUNK):
        c = PrefillChunk(0, a, a + CHUNK)
        rows = rotate_chunk_tokens(ids[a : a + CHUNK].tolist(), a, 8)
        tokens = _upload_ids(torch.tensor(rows, dtype=torch.int32).view(8, 1, 640), mesh, (8, 4), 0)
        payloads.append((c, tokens, device_record(chunk_record_words(c), mesh)))
    # Warm both device copies. Leave a valid start-zero request in the captured inputs.
    _, tokens, meta = payloads[0]
    ttnn.copy(meta, runtime.records[0])
    ttnn.copy(tokens, runtime.ids)
    ttnn.synchronize_device(mesh)
    return payloads


def _measure(runtime, cache, payloads, group, cutoff, production):
    mesh = runtime.mesh_device
    pending = deepcopy(cache.state)
    spans = []
    for first in range(0, len(payloads), group):
        batch = payloads[first : first + group]
        returned = []
        submit = perf_counter_ns()
        for c, tokens, metadata in batch:
            if production:
                runtime.prefill_chunk(tokens, cache, slot_id=0, actual_start=c.actual_start, actual_end=c.actual_end)
            else:
                pending.validate(c)
                dispatch = cutoff is not None and c.actual_start >= cutoff
                # Both copies and every trace segment share CQ0. The next writes
                # follow the prior replay on that queue, including manager changes.
                ttnn.copy(metadata, runtime.records[0])
                ttnn.copy(tokens, runtime.ids)
                try:
                    runtime.traces[1, dispatch].replay(sync=False)
                except BaseException:
                    # Match FlashRuntime failure cleanup if a manager switch only partially completed.
                    mesh.clear_loaded_sub_device_manager()
                    runtime.overlap.ccl.reset_sparse_mla_overlap_semaphores()
                    raise
                pending.commit(c)
            returned.append(perf_counter_ns())
        if not production:
            ttnn.synchronize_device(mesh)
            for c, _, _ in batch:
                cache.state.commit(c)
        end = perf_counter_ns()
        spans.append(dict(start=first * CHUNK, count=len(batch), submit_ns=submit, return_ns=returned, end_ns=end))
    assert cache.state.ends == [len(payloads) * CHUNK, 0]
    return spans


def _arm(runtime, cache, reader, payloads, name, group, cutoff):
    mesh = runtime.mesh_device
    production = name == "production"
    warmup = _measure(runtime, cache, payloads[:WARMUP_CHUNKS], group, cutoff, production)
    before = mesh.num_program_cache_entries()
    samples = _measure(runtime, cache, payloads, group, cutoff, production)
    after = mesh.num_program_cache_entries()
    active = sum(s["end_ns"] - s["submit_ns"] for s in samples)
    wall = samples[-1]["end_ns"] - samples[0]["submit_ns"]
    print(
        f"[coding] {name} group={group} cutoff={cutoff} {active/PROBE_COUNT/1e6:.3f} ms/chunk new_programs={after-before}",
        flush=True,
    )
    # All four snapshots per active layer, every page of the final chunk
    # for every compressed KV and index owner, and replica checks on each read.
    digests = reader.final_records(0, COUNT - CHUNK, COUNT)
    assert len(digests) == 28
    return dict(
        group=group,
        cutoff=cutoff,
        warmup=warmup,
        samples=samples,
        active_ns=active,
        wall_ns=wall,
        probe_groups={i: i // group for i in PROBE_CHUNKS},
        cache_entries=[before, after],
        final_records={f"{cid}:{layer}": digest.hex() for (cid, layer), digest in digests.items()},
    )


@contextmanager
def timing_session(mesh_device, runtime, cache, ids, tmp_path):
    """Own the two plain traces and their inputs. Yield the chosen threshold for optional profiling."""
    assert ids.shape == (COUNT,) and ids.dtype == torch.int32
    assert hashlib.sha256(ids.numpy().tobytes()).hexdigest() == DIGEST
    assert runtime.sink is runtime.service is None and runtime.dispatch_from == DEFAULT
    assert runtime.overlap is not None and runtime.stage.scratch.dispatch_max is not None
    assert ttnn.get_current_command_queue_id_for_thread() == 0
    dest = Path(os.environ["FLASH_SC1_METRICS_DIR"]) / "timing.json"
    assert not dest.exists()
    short = os.getenv("FLASH_CODE_CUTOFF")
    reference = os.getenv("FLASH_CODE_REFERENCE")
    assert short is not None or reference, "Sweep requires a same-input shared producer reference"
    variants = {}
    raw = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        token_sha256=DIGEST,
        chunk_size=CHUNK,
        count=PROBE_COUNT,
        capacity=CAPACITY,
        variants=variants,
    )
    if reference:
        producer = json.loads(Path(reference).read_text())
        assert producer["source"] == "agentic_cc.tokens.safetensors" and producer["warmup_chunks"] == WARMUP_CHUNKS
        raw["producer"] = producer["final_records"]

    def save():
        tmp = dest.with_suffix(".partial")
        tmp.write_text(json.dumps(raw, allow_nan=False) + "\n")
        tmp.replace(dest)

    def run(name, group, cutoff):
        result = variants[name] = _arm(runtime, cache, reader, payloads, name, group, cutoff)
        expected = raw.get("producer", variants["production"]["final_records"])
        assert expected.keys() == result["final_records"].keys()
        result["mismatches"] = [k for k, digest in expected.items() if result["final_records"][k] != digest]
        save()

    try:
        payloads = _stage(mesh_device, runtime, ids)
        runtime.capture_trace(cache)
        assert set(runtime.traces) == {(1, False), (1, True)}
        assert all(trace.cq_id == 0 for trace in runtime.traces.values())
        reader = RecordReader(cache, tmp_path)
        raw["memory"] = {}
        for name in ("DRAM", "TRACE", "L1", "L1_SMALL"):
            view = ttnn.get_memory_view(mesh_device, getattr(ttnn.BufferType, name))
            raw["memory"][name] = dict(
                allocated_per_bank=view.total_bytes_allocated_per_bank,
                contiguous_per_bank=view.largest_contiguous_bytes_free_per_bank,
            )
        run("production", 1, DEFAULT)
        chosen = DEFAULT if short is None else None if short == "gather" else int(short)
        assert chosen is None or (0 <= chosen < COUNT and chosen % CHUNK == 0)
        if short is None or os.getenv("FLASH_CODE_SINGLE") == "1":
            if chosen != DEFAULT:
                run("single_default", 1, DEFAULT)
                run("triple_default", 3, DEFAULT)
            run("single", 1, chosen)
        run("triple", 3, chosen)
        if short is None:
            for cutoff in (0, 51200, 256000, None):
                run("gather" if cutoff is None else f"dispatch{cutoff}", 3, cutoff)
            valid = [
                v
                for v in variants.values()
                if v["group"] == 3 and not v["mismatches"] and len(set(v["cache_entries"])) == 1
            ]
            assert valid, "No warm triple matched the producer"
            chosen = min(valid, key=lambda v: v["active_ns"])["cutoff"]
            run("repeat", 3, chosen)
        raw["selected"] = chosen
        save()
        assert not {k: v["mismatches"] for k, v in variants.items() if v["mismatches"]}
        assert all(len(set(v["cache_entries"])) == 1 for v in variants.values())
        yield chosen
    finally:
        runtime.release_trace()


@pytest.mark.skipif(not os.getenv("FLASH_SC1_METRICS_DIR"), reason="Dedicated coding diagnostic")
@sc1_marks[0]
@sc1_marks[1]
@sc1_marks[2]
@sc1_marks[3]
def test_code_timing(mesh_device, monkeypatch, tmp_path):
    ids = load_file(os.environ["FLASH_SC1_PROBE_IDS"])["token_ids"]
    runtime, cache, _, _ = _prepare(mesh_device, True, monkeypatch, CAPACITY, defer_capture=True)
    with timing_session(mesh_device, runtime, cache, ids, tmp_path):
        pass
