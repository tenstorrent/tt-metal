# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serving contract, "Adapter and table" (gates adapter, the hackathon's K.2): tt-metal's real prefill runner, fed the
way tt-d-gen serves it, its DSA KV and GDP state read through the table the model exports and checked with
tt-d-gen's own code.

  runner    `python -m models.demos.common.prefill.runners.prefill_runner` as a subprocess on this mesh, mock migration
            (PREFILL_ENABLE_MIGRATION=0 on this tt-metal: table and device map stay on disk, no worker), host-sink
            layer acks (the ack_d2h answer), every brought-up layer, the answer's slot count, FABRIC_2D (the spec's)
  feeder    bringup_fw.testing.dgen_engine.feeder(): tt-d-gen's engine (the driver subprocess on the runner's H2D
            service and its layer-completion ring /tt_prefill_layer_completions_<service_id>) when built; else the
            server's own plan and payload pushed over the H2D service (server_rules: chunk plan, pull-back, PAD_ID,
            SP reshuffle, interleave), the completions drained with tt-metal's own ring reader. Prints which one ran.
  scenario  two slots interleaved, two requests each (prompts are prefixes of a golden's tokens). Prefix reuse off (the
            default answer): kv_block_size = max_seq (tt-d-gen's recipe for a recurrent model, models/README.md), so
            every request starts at 0 and the GDP state must reset; cold prompts ending mid-record and 32 early.
            Prefix reuse on: a short request ending on a 64-aligned position on each slot, then follow-ups from
            there: one to max_seq (its last chunk pulled back to max_seq - chunk over rows the state already holds),
            one to where that chunk started (same history, no pull-back)
  checks    every request reaches PREFILL_DONE at its length, admitted at the resident the server's rules give (the
            acks retire every chunk, one per served layer); decode's 19-config table (agentic-models #514): 16 Kv
            configs of 1088 B (00_k_b0..07_k_b7, 08_v_b0..15_v_b7: config bj's record at position 32 c is the bfloat8_b page of the
            4 tokens 32 c + 4 j .. + 3, one 16x16 face per token, decode's layout; at config b0's address + 1088 * j), 16_index_k (8192 B), all on the DSA layers with the kv_extent positions;
            17_gdp_s (352 tokens, 16384 B, 80 segments) and 18_gdp_conv (32 tokens, 384 B, 880 segments) Snapshot
            configs on the GDP layers (both decode copies, every slot the same segments), every record
            present, 64-byte aligned, inside its bank, none overlapping (kv_table.layout_failures and the same rule
            over every record), the bytes per layer tt-d-gen's tables.py lays out for that profile; every record read
            over UMD (replicas equal), the DSA records dumped as kv_dram_poke does and loaded with tt-d-gen's
            kv_dump_compare.py (coverage, decode; the 8 K / V page configs decoded with decode_ref.kv_page_tokens and assembled token by token into [n, 256]): vs the golden PCC >= max(0.93, the spec's state threshold) and every token's own PCC >= 0.9, the
            pad rows of the last record zero; the two GDP copies byte-identical, the first decoded by adapter.snapshot_state vs the golden's
            snapshot at the request's length, and S / conv independently decoded with decode_ref (S as 8 face-ordered tiles,
            conv record g * 11 + x over conv_record_channels) vs the golden; the two final requests byte-identical over the range both computed
            from the same history (reuse on: the reused prefix and the pulled-back overlap; off: the shorter one)

Metrics: runner_feeder_engine, runner_layout_failures, runner_records_missing, runner_kv_pcc_min, runner_state_pcc_min,
runner_bytecmp_failed, runner_pad_nonzero, contract_failed_runner.
"""

from __future__ import annotations

import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from bringup_fw.core import metrics
from bringup_fw.testing import dgen_engine as DE
from bringup_fw.testing import kv_table
from bringup_fw.testing import server_rules as R
from bringup_fw.testing.contract import contract_rung
from bringup_fw.testing.harness import device_timeout, impl_mode, seq_major, spec

from models.demos.nemochonk_flash_422b_a24b_preview.tests.bringup.contract import _common as C
from models.demos.nemochonk_flash_422b_a24b_preview.tests.bringup.contract import decode_ref as DR

s = spec()
G = C.Geometry(s)
MODEL = s.get("contract.adapter") or s.model
SLOTS = int(C.answer(s, "slots"))
REUSE = C.flag(s, "prefix_reuse")
ACK_D2H = C.flag(s, "ack_d2h")
KV_BLOCK = R.KV_BLOCK if REUSE else G.max_seq  # max_seq: no prompt fills a block, every request starts at 0
N_ACK = len(G.layers)  # completions per chunk: every served layer (the runner's layer_completion_layout)
KINDS = {"key": "key", "value": "value", "index": "index_key", "gdp_state": "gdp_state", "conv_state": "conv_state"}
TIMEOUT_S = int(s.get("box.test_timeout_s")) - 300  # inside the pytest timeout, so the runner is shut down cleanly
STALL_S = 1200  # no new runner / feeder output for this long: stalled (model load and compile print as they go)
RUNNER_OP_TIMEOUT_S = 600  # the safe runner's 5 s dispatch timeout kills a runner waiting for its next chunk


# ---------------------------------------------------------------- the scenario
def scenario():
    """(turns by slot, the byte-identical range of the two final requests, golden rung, {length: (rung, at)} of the
    GDP snapshots the finals are checked against)."""
    if REUSE:
        res = R.KV_BLOCK * max(1, round(G.chunk * 0.575 / R.KV_BLOCK))
        res = next(
            r
            for r in [res] + list(range(R.KV_BLOCK, G.max_seq - G.chunk, R.KV_BLOCK))
            if r % G.chunk and R.pulled_back(R.chunk_plan(G.max_seq, r, G.chunk, G.max_seq))
        )
        short = R.chunk_plan(G.max_seq, res, G.chunk, G.max_seq)[-2][1]
        rung = C.rung_with(s, G.chunk, G.max_seq // G.chunk)
        return {0: [res, G.max_seq], 1: [res, short]}, short, rung, {G.max_seq: (rung, None)}
    rung = C.rung_with(s, G.chunk, 2)
    mid = 2 * G.chunk - G.chunk // 2 + 17
    mid = mid - 1 if mid % C.RECORD == 0 else mid
    tail = G.chunk - G.tail
    turns = {0: [mid, 2 * G.chunk], 1: [G.chunk, tail]}
    return turns, tail, rung, {2 * G.chunk: (rung, None), tail: (contract_rung(s), tail)}


def requests_of(turns: dict, tokens) -> list[dict]:
    out = []
    for slot, lens in turns.items():
        prev = None
        for j, n in enumerate(lens):
            name = f"s{slot}t{j}"
            out.append(
                {
                    "name": name,
                    "token_ids": tokens[:n].tolist(),
                    "after": prev,
                    "len": n,
                    "prev_len": None if prev is None else lens[j - 1],
                }
            )
            prev = name
    return out


def read_device_map(path: Path) -> dict:
    raw = path.read_text()
    try:
        return {tuple(int(x) for x in k.split(":")): int(v) for k, v in json.loads(raw).items()}
    except json.JSONDecodeError:
        return {(int(a), int(b)): int(c) for a, b, c in (ln.split() for ln in raw.splitlines() if ln.strip())}


# ---------------------------------------------------------------- processes
class Proc:
    def __init__(self, name: str, argv, env, log: Path, cwd):
        self.name, self.log = name, log
        self.fh = open(log, "w")
        self.p = subprocess.Popen(
            argv, env=env, cwd=cwd, stdout=self.fh, stderr=subprocess.STDOUT, start_new_session=True
        )

    def alive(self) -> bool:
        return self.p.poll() is None

    def size(self) -> int:
        return self.log.stat().st_size if self.log.exists() else 0

    def tail(self, n: int = 25) -> str:
        lines = self.log.read_text(errors="replace").splitlines() if self.log.exists() else []
        return "\n".join(f"    [{self.name}] {ln}" for ln in lines[-n:])


class Watch:
    """Bounded waiting: fails at once when the runner exits, when a watched process exits non-zero, when nothing new
    is printed for STALL_S, or at the deadline."""

    def __init__(self, runner: Proc, deadline: float):
        self.runner, self.deadline = runner, deadline
        self.others: list[Proc] = []

    def until(self, done, what: str, poll_s: float = 1.0):
        last, sizes = time.monotonic(), None
        while True:
            if done():
                return
            if not self.runner.alive():
                pytest.fail(
                    f"the runner exited ({self.runner.p.returncode}) while {what}\n{self.runner.tail()}", pytrace=False
                )
            for p in self.others:
                if not p.alive() and p.p.returncode != 0:
                    pytest.fail(
                        f"{p.name} exited {p.p.returncode} while {what}\n{p.tail()}\n{self.runner.tail()}",
                        pytrace=False,
                    )
            now = time.monotonic()
            cur = [p.size() for p in [self.runner, *self.others]]
            if cur != sizes:
                sizes, last = cur, now
            elif now - last > STALL_S:
                pytest.fail(
                    f"no progress for {STALL_S} s while {what}\n{self.runner.tail()}"
                    + "".join(f"\n{p.tail()}" for p in self.others),
                    pytrace=False,
                )
            if now > self.deadline:
                pytest.fail(f"timed out while {what}\n{self.runner.tail()}", pytrace=False)
            time.sleep(poll_s)


def runner_env(sid: str, table: Path, dmap: Path) -> dict:
    env = dict(os.environ)
    env.update(
        PREFILL_MODEL=MODEL,
        PREFILL_SP=str(G.sp),
        PREFILL_TP=str(G.tp),
        PREFILL_NUM_LAYERS=str(len(G.layers)),
        PREFILL_CHUNK_SIZE=str(G.chunk),
        PREFILL_MAX_SEQ_LEN=str(G.max_seq),
        PREFILL_NUM_USERS=str(SLOTS),
        PREFILL_H2D_SERVICE_ID=sid,
        PREFILL_HF_MODEL=str(s.get("paths.hf")),
        PREFILL_FABRIC_MODE={"FABRIC_2D": "2d", "FABRIC_1D": "1d"}.get(s.get("box.device_params.fabric_config"), "2d"),
        PREFILL_ENABLE_MIGRATION="0",
        PREFILL_MIGRATION_EXPORT_TO_FILE="0",
        PREFILL_MIGRATION_TABLE_PATH=str(table),
        PREFILL_MIGRATION_DEVICE_MAP_PATH=str(dmap),
        PREFILL_LAYER_ACK_D2H="1" if ACK_D2H else "0",
        TT_METAL_OPERATION_TIMEOUT_SECONDS=str(RUNNER_OP_TIMEOUT_S),
    )
    return env


def connect_retry(watch: Watch, what: str, fn):
    out = {}

    def done():
        try:
            out["v"] = fn()
            return True
        except Exception as e:  # noqa: BLE001  (not published yet: the runner is still loading)
            out["err"] = e
            return False

    watch.until(done, what, poll_s=5.0)
    return out["v"]


FED = {}  # the pusher's own H2D connection, when it ran: the sentinel goes over it


def send_sentinel(sid: str, timeout_s: float) -> None:
    """The runner's shutdown sentinel (metadata -1, -1, -1), as prefill_producer and dgen_engine send it."""
    svc = FED.get("svc")
    if svc is None:
        DE.send_shutdown(sid, timeout_s=timeout_s)
        return
    payload = np.ones(svc.payload_size_bytes() // 4, dtype=np.uint32).reshape(G.sp, 1, -1)
    svc.forward_to_tensor_bytes(payload, metadata=struct.pack("<3i", -1, -1, -1))
    svc.barrier()


def shutdown_runner(runner: Proc, sid: str, sentinel_sent: bool) -> None:
    """The runner's own shutdown: the all -1 sentinel, then SIGTERM, then SIGKILL (its documented hard fallback)."""
    if not runner.alive():
        return
    if not sentinel_sent:
        try:
            send_sentinel(sid, 60)
        except Exception as e:  # noqa: BLE001
            print(f"shutdown sentinel not sent: {type(e).__name__}: {e}", flush=True)
    for sig, wait_s in ((None, 300), (signal.SIGTERM, 120), (signal.SIGKILL, 30)):
        if sig is not None:
            print(f"runner still up: {sig.name}", flush=True)
            os.killpg(runner.p.pid, sig)
        try:
            runner.p.wait(wait_s)
            return
        except subprocess.TimeoutExpired:
            continue


# ---------------------------------------------------------------- feeders
def feed_engine(build, watch: Watch, sid: str, requests: list[dict], work: Path) -> dict:
    """tt-d-gen's engine: admits and pumps until every request is PREFILL_DONE; {name: {slot, resident, ...}}."""
    plan = DE.write_plan(
        work / "plan.json",
        service_id=sid,
        chunk=G.chunk,
        layers_per_chunk=N_ACK,
        sp=G.sp,
        max_slots=SLOTS,
        max_seq=G.max_seq,
        kv_block_size=KV_BLOCK,
        requests=[{k: r[k] for k in ("name", "token_ids", "after")} for r in requests],
        # the runner master's ring (prefill_config.hpp; layer_completion_ring_reader.scheduler_shm_name)
        ack_shm_name=f"/tt_prefill_layer_completions_{sid}",
        connect_timeout_ms=TIMEOUT_S * 1000,
        run_timeout_s=TIMEOUT_S,
        stall_s=STALL_S,
    )
    out = work / "driver_out.json"
    driver = Proc("dgen driver", build.argv(str(plan), str(out)), None, work / "driver.log", s.repo)
    watch.others.append(driver)
    watch.until(lambda: not driver.alive(), "tt-d-gen's engine drives the requests")
    rec = json.loads(out.read_text()) if out.is_file() else {}
    print(driver.tail(40), flush=True)
    if driver.p.returncode != 0 or not rec.get("ok"):
        pytest.fail(
            f"tt-d-gen's engine failed (exit {driver.p.returncode}): {rec.get('errors')}\n{driver.tail()}",
            pytrace=False,
        )
    watch.others.remove(driver)
    return rec["requests"]


def feed_server_plan(watch: Watch, sid: str, turns: dict, tokens) -> dict:
    """The server's plan and payload over the runner's H2D service (as the engine injects them); the completions
    drained with tt-metal's ring reader, chunk by chunk."""
    import threading

    from ttnn._experimental.layer_completion import LayerCompletionQueue

    import ttnn
    from models.demos.common.prefill.runners.layer_completion_ring_reader import (
        LayerCompletionDrain,
        scheduler_shm_name,
    )

    pushes = R.interleave(turns, G.chunk, G.max_seq, KV_BLOCK)
    svc = connect_retry(
        watch, "waiting for the runner's H2D service", lambda: ttnn.H2DStreamService.connect(sid, timeout_ms=5000)
    )
    FED["svc"] = svc
    ring = connect_retry(
        watch,
        "waiting for the runner's layer-completion ring",
        lambda: LayerCompletionQueue.connect(scheduler_shm_name(sid), connect_timeout_ms=5000),
    )
    drain = LayerCompletionDrain(ring, num_layers=N_ACK, chunk_layers=N_ACK).start()
    state = {"err": None}

    def push_all():
        try:
            for p in pushes:
                payload = R.server_payload(tokens[p.start : p.end], p.start, p.end, G.chunk, G.sp)
                svc.forward_to_tensor_bytes(payload, metadata=struct.pack("<3I", p.slot, p.start, p.end))
                print(f"pushed slot {p.slot} turn {p.turn} chunk {p.chunk_idx} [{p.start}, {p.end})", flush=True)
            svc.barrier()
        except Exception as e:  # noqa: BLE001  (reported by the watcher below)
            state["err"] = e

    th = threading.Thread(target=push_all, daemon=True)
    th.start()
    want = len(pushes) * N_ACK

    def done():
        if state["err"] is not None:
            pytest.fail(f"H2D push failed: {type(state['err']).__name__}: {state['err']}", pytrace=False)
        if drain._error is not None:
            pytest.fail(f"layer completions: {type(drain._error).__name__}: {drain._error}", pytrace=False)
        return drain.reader.total_layers >= want and not th.is_alive()

    watch.until(done, f"the runner completes {want} layer-chunks ({len(pushes)} chunks x {N_ACK})", poll_s=0.2)
    time.sleep(2.0)
    got = drain.stop()
    if got != want:
        pytest.fail(
            f"layer completions: {got} for {len(pushes)} chunks, want {N_ACK} per chunk ({want})", pytrace=False
        )
    res = {}
    for slot, lens in turns.items():
        prev = 0
        for j, n in enumerate(lens):
            r = R.follow_up_resident(prev, n, KV_BLOCK) if j else 0
            res[f"s{slot}t{j}"] = {"slot": slot, "resident": r, "done_position": n, "prompt_len": n}
            prev = n
    return res


# ---------------------------------------------------------------- the table
def lookup(table, layer: int, pos: int, slot: int, c: int):
    """(noc_addr, size, device group) of one entry; size 0 when the entry is unset or off the config."""
    try:
        loc = table.lookup(layer, pos, slot, c)
    except Exception:  # noqa: BLE001  (a position past a Snapshot config's extent)
        return (0, 0, -1)
    return (int(loc.noc_addr), int(loc.size_bytes), int(loc.device_group_index))


def overlap_failures(records: dict) -> list[str]:
    """Every record (any config) 64-byte aligned, inside its bank, no two overlapping in one bank of one device group."""
    fails, banks = [], {}
    for k, (addr, size, dg) in records.items():
        lo = addr & 0xFFFFFFFF
        if lo % kv_table.ALIGN:
            fails.append(f"record {k} at {lo:#x} not {kv_table.ALIGN}-byte aligned")
        if lo + size > 1 << 32:
            fails.append(f"record {k} [{lo:#x}, +{size}) runs past the end of bank {addr >> 32}")
        banks.setdefault((dg, addr >> 32), []).append((lo, lo + size, k))
    for (dg, bank), iv in banks.items():
        iv.sort()
        for (a0, a1, ka), (b0, b1, kb) in zip(iv, iv[1:]):
            if b0 < a1:
                fails.append(f"records {ka} and {kb} overlap in device group {dg} bank {bank}")
                break
    return fails[:10]


def check_table(table, adapter, tables, fails: list) -> dict:
    """The 19 configs (decode's P/D table, agentic-models #514), their coverage and layout, and the bytes tt-d-gen's
    tables.py derives; {kind: [config ids]} (key / value: the 8 page configs in order)."""
    import ttnn
    from collections import Counter

    D = ttnn.experimental.disaggregation
    n_cfg = table.num_configs()
    want_cfgs = G.configs
    if n_cfg != len(want_cfgs):
        fails.append(f"table: {n_cfg} configs, want {len(want_cfgs)} ({', '.join(c['name'] for c in want_cfgs)})")
        return {}
    kinds: dict = {}
    for c, w in enumerate(want_cfgs):
        k = adapter.cache_kind(c)
        if k != w["kind"]:
            fails.append(f"adapter.cache_kind({c}) = {k!r}, want {w['kind']!r} (config {w['name']})")
        kinds.setdefault(w["kind"], []).append(c)
    kv_ids = [c for c, w in enumerate(want_cfgs) if not w["snapshot"]]  # configs 0..16: ids == layout config index
    snap_ids = [c for c, w in enumerate(want_cfgs) if w["snapshot"]]
    for name, w in G.width.items():
        if w % 32 or (name != "index_key" and w // 32 != C.TILE_COLS):
            fails.append(f"{name}: width {w}; the 8 four-token-page K/V configs need [n, {32 * C.TILE_COLS}] rows")
    records, all_records = {}, {}
    for c, w in enumerate(want_cfgs):
        cfg = table.config(c)
        snap = w["snapshot"]
        want_type = D.KvChunkTensorType.Snapshot if snap else D.KvChunkTensorType.Kv
        tag = f"config {c} ({w['name']})"
        if cfg.tensor_type != want_type:
            fails.append(f"table {tag}: tensor_type {cfg.tensor_type}, want {want_type}")
        if int(cfg.num_slots) < SLOTS:
            fails.append(f"table {tag}: {int(cfg.num_slots)} slots, want >= {SLOTS}")
        if int(cfg.num_layers) != len(G.layers):
            fails.append(f"table {tag}: {int(cfg.num_layers)} layers, want the {len(G.layers)} served")
        got = (int(cfg.chunk_n_tokens), int(cfg.chunk_size_bytes), int(cfg.max_sequence_length))
        want = (w["tokens"], w["bytes"], w["extent"])
        if got != want:
            fails.append(
                f"table {tag}: (chunk_n_tokens, chunk_size_bytes, max_sequence_length) {got}, want {want} "
                "(decode's P/D table, agentic-models #514)"
            )
        step = int(cfg.chunk_n_tokens)
        # K / V / index: the ladder's positions are the ones written (the extent is decode's context); a Snapshot
        # config's whole synthetic window
        positions = range(0, w["extent"] if snap else G.max_seq, max(step, 1))
        held = set()
        for slot in range(SLOTS):
            for layer in G.layers:
                for p in positions:
                    rec = lookup(table, layer, p, slot, c)
                    if rec[1]:
                        all_records[(slot, layer, p, c)] = rec
                        held.add(layer)
                        if not snap:
                            records[(slot, layer, p, c)] = rec
        want_layers = set(G.gdp if snap else G.dsa)
        if held != want_layers:
            fails.append(f"table {tag} covers layers {sorted(held)}, want {sorted(want_layers)}")
        if not snap and held:
            # the last position of the extent exists too (the KV Manager moves up to the decode context)
            tail = w["extent"] - step
            if not lookup(table, min(held), tail, 0, c)[1]:
                fails.append(f"table {tag}: no record at the extent's last position {tail}")
        if snap:
            counts = Counter((sl, ly) for (sl, ly, _, cc) in all_records if cc == c)
            segs = w["extent"] // step
            bad = {(sl, ly): counts.get((sl, ly), 0) for sl in range(SLOTS) for ly in G.gdp
                   if counts.get((sl, ly), 0) != segs}
            if bad:
                fails.append(
                    f"table {tag}: segments per (slot, layer) {dict(list(bad.items())[:4])}, want {segs} "
                    f"({segs // C.GDP_COPIES} x {C.GDP_COPIES} decode copies) on every slot and GDP layer"
                )
    layout = kv_table.layout_failures(records, G.dsa, SLOTS, G.max_seq, len(kv_ids))
    layout += overlap_failures(all_records)
    # K / V bank striping: config bj's record is the 1088-byte page j of the 8704-byte run (8 pages = 32 tokens), so its address
    # is config b0's + 1088 * j in the same bank (the intended mapping; serving_contract.md)
    stripe = []
    for first in (0, C.TILE_COLS):
        for (slot, layer, p, c), (addr, _, dg) in records.items():
            if c == first:
                for j in range(1, C.TILE_COLS):
                    got = records.get((slot, layer, p, first + j))
                    if got is None or got[0] != addr + 1088 * j or got[2] != dg:
                        stripe.append((slot, layer, p, first + j))
    if stripe:
        layout.append(
            f"{len(stripe)} K/V tile records not at config b0's address + 1088 * j in its bank, e.g. {stripe[:3]}"
        )
    metrics.record("runner_layout_failures", len(layout))
    fails += [f"table layout: {f}" for f in layout]

    # the bytes per layer tt-d-gen's table tooling plans for this profile (tables.py)
    roles = [w["name"] for w in want_cfgs]
    cfgs = [table.config(c) for c in range(n_cfg)]
    by_layer = [sorted({roles[c] for c in (snap_ids if i in G.gdp else kv_ids)}) for i in G.layers]
    profile = {
        "configs": n_cfg,
        "config_role": roles,
        "config_chunk_size_bytes": [int(x.chunk_size_bytes) for x in cfgs],
        "config_chunk_n_tokens": [int(x.chunk_n_tokens) for x in cfgs],
        "config_max_seq_len": [int(x.max_sequence_length) for x in cfgs],
        "config_tensor_type": ["snapshot" if c in snap_ids else "kv" for c in range(n_cfg)],
        "layer_pattern": [{"slot": r, "repeat": 1} for r in by_layer],
    }
    engine = SimpleNamespace(
        num_layers=len(G.layers),
        chunk_size_bytes=G.record_bytes["key"],
        chunk_tokens=C.RECORD,
        max_seq_tokens=G.max_seq,
        dram_base=None,
    )
    ep = SimpleNamespace(id=0, name="prefill-0", num_slots=SLOTS, hosts=["prefill-0"], table_spec=profile)
    cfg_ns = SimpleNamespace(engine=engine, epochs=[])
    print(f"table profile (tt-d-gen tables.py): {json.dumps(tables.table_profile(cfg_ns, ep))}", flush=True)
    want_kv = tables.layer_chunk_bytes(cfg_ns, ep)
    got_kv = [sum(all_records.get((0, i, 0, c), (0, 0, 0))[1] for c in kv_ids) for i in G.layers]
    if got_kv != want_kv:
        fails.append(f"KV bytes per position per table layer {got_kv}, tt-d-gen's tables.py lays out {want_kv}")
    for i in G.gdp:
        want = tables.command_bytes(cfg_ns, ep, (i, i + 1), G.max_seq, "checkpoints_only")[1]
        got = sum(v[1] for (sl, ly, _, c), v in all_records.items() if sl == 0 and ly == i and c in snap_ids)
        if got != want:
            fails.append(f"layer {i}: snapshot bytes {got} per slot, tt-d-gen's tables.py moves {want} (whole window)")
    return kinds


# ---------------------------------------------------------------- the KV and the state through the table
def token_pccs(dev: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Per-token (row) Pearson correlation of dev [n, w] against gold [n, w]; 0 where a row is constant / NaN."""
    d = dev.astype(np.float64) - dev.astype(np.float64).mean(axis=1, keepdims=True)
    g = gold.astype(np.float64) - gold.astype(np.float64).mean(axis=1, keepdims=True)
    den = np.sqrt((d * d).sum(axis=1) * (g * g).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (d * g).sum(axis=1) / den
    return np.where(np.isfinite(out), out, 0.0)


TOKEN_PCC_MIN = 0.9  # every token's own row (a token-order or page-slot mistake leaves it near 0 or negative)


def check_kv(reader, kdc, kinds, g, slot: int, n: int, work: Path, case: str, fails: list) -> dict:
    """Dump slot's DSA records over [0, n) per config, load them with kv_dump_compare, PCC vs the golden; the dumps
    ({config id: dump}). key / value: 8 configs of one four-token bfloat8_b page each (decode's layout, decode_ref):
    config j's record at position 32 c holds tokens 32 c + 4 j .. 32 c + 4 j + 3 as faces 0..3, so the rows are
    assembled token by token from the 8 configs' records and compared with the golden: PCC >= the threshold over the
    whole [n, 256] and every token's own PCC >= TOKEN_PCC_MIN. index_key: one 32-token bf16 tile record per config."""
    dumps, pccs = {}, []
    for kind in ("key", "value", "index"):
        name = C.KV_NAMES[("key", "value", "index").index(kind)]
        ids = kinds[kind]
        paged = kind != "index"  # key / value: the four-token page configs
        w = G.width[name]
        rb = G.configs[ids[0]]["bytes"]
        ok_ids = []
        for c in ids:
            d = work / f"{case}_slot{slot}_{name}_c{c}"
            reader.dump(d, slot, G.dsa, 0, n, config=c)
            try:
                dump = kdc.load_dump(str(d), slot=slot, chunk_bytes=rb)
                kdc.coverage(dump, G.dsa, 0, n)
            except ValueError as e:
                metrics.record("runner_records_missing", 1)
                fails.append(f"{case} {name} (config {c}): {e}")
                continue
            dumps[c] = dump
            ok_ids.append(c)
        if ok_ids != ids:
            continue
        for layer in G.dsa:
            gold = seq_major(g.state(layer)[name])[:n].numpy()
            if paged:
                n_rec = -(-n // C.RECORD)
                full = DR.rows_from_kv_records(lambda j, r: dumps[ids[j]][(layer, r * C.RECORD)], n_rec)
                dev = full[:n]
                tp = token_pccs(dev, gold)
                worst = int(np.argmin(tp))
                tok_ok = float(tp.min()) >= TOKEN_PCC_MIN
                metrics.record(f"runner_tokpcc_{case}_{name}_L{layer:02d}", float(tp.min()))
                if not tok_ok:
                    fails.append(
                        f"{case}: layer {layer} {name}: token {worst} (page config {worst // 4 % 8} of record "
                        f"{worst // C.RECORD}, face {worst % 4}) own pcc {tp[worst]:.4f} < {TOKEN_PCC_MIN}; "
                        f"{int((tp < TOKEN_PCC_MIN).sum())} of {n} tokens below (token order / page layout, "
                        "serving_contract.md: K/V pages)"
                    )
                if n % C.RECORD and np.any(full[n:] != 0):
                    metrics.record("runner_pad_nonzero", 1)
                    fails.append(
                        f"{case}: layer {layer} {name}: pad rows [{n}, {n_rec * C.RECORD}) of the last record not zero"
                    )
            else:
                cols = [
                    kdc.reassemble(dumps[c], layer, 0, n, dtype=G.dump_dtypes[name], width=w, storage="tile")
                    for c in ids
                ]
                dev = np.concatenate(cols, axis=1)
            p = kdc.pcc(dev, gold)
            p = 0.0 if p != p else p
            pccs.append(p)
            metrics.record(f"runner_pcc_{case}_{name}_L{layer:02d}", p)
            ok = p >= G.kv_thr
            print(
                f"{'ok  ' if ok else 'FAIL'} {case} slot {slot} layer {layer} {name} [0, {n}): pcc {p:.6f} "
                f"(>= {G.kv_thr})" + (f", min token pcc {tp.min():.4f} (>= {TOKEN_PCC_MIN})" if paged else ""),
                flush=True,
            )
            if not ok:
                fails.append(f"{case}: layer {layer} {name} (configs {ids[0]}..{ids[-1]}) pcc {p:.5f} < {G.kv_thr}")
            if not paged and n % C.RECORD:
                pos = R.align_down(n, C.RECORD)
                for c in ids:
                    pad = kdc.decode_chunk(
                        dumps[c][(layer, pos)], dtype=G.dump_dtypes[name], width=w, storage="tile"
                    )[n % C.RECORD :]
                    if np.any(pad != 0):
                        metrics.record("runner_pad_nonzero", 1)
                        fails.append(
                            f"{case}: layer {layer} {name} (config {c}): pad rows [{n}, {pos + C.RECORD}) of the "
                            "last record not zero"
                        )
    if pccs:
        metrics.record("runner_kv_pcc_min", min(pccs))
    return dumps


def check_state(reader, adapter, table, golden_at, slot: int, n: int, case: str, fails: list, pccs: list) -> None:
    """The GDP state of slot through the table's Snapshot configs: both decode copies of every segment byte-identical,
    then the first copy decoded by the adapter, vs the golden at n."""
    if n not in golden_at:
        print(f"{case}: no golden GDP snapshot at {n}; state not checked", flush=True)
        return
    decode = getattr(adapter, "snapshot_state", None)
    if not callable(decode):
        fails.append(
            "not built: adapter.snapshot_state(table, read, slot, layer) -> {gdp_state, conv_state} "
            "(serving_contract.md, Adapter and table)"
        )
        return
    g, at = golden_at[n]
    s_id, conv_id = (c for c, w in enumerate(G.configs) if w["snapshot"])
    for layer in G.gdp:
        cache = {}

        def read(c, pos, _l=layer, _cache=cache):
            if (c, pos) not in _cache:
                _cache[(c, pos)] = reader.record(slot, _l, pos, c)
            return _cache[(c, pos)]

        for c in (s_id, conv_id):
            w = G.configs[c]
            half = w["extent"] // w["tokens"] // C.GDP_COPIES  # segments per decode copy: 40 heads / 440 groups
            diff = [
                i
                for i in range(half)
                if read(c, i * w["tokens"]) != read(c, (half + i) * w["tokens"])
            ]
            if diff:
                fails.append(
                    f"{case} slot {slot} layer {layer} {w['name']}: {len(diff)} of {half} segments differ between "
                    f"the two decode copies (segment i and {half} + i must be byte-identical), e.g. {diff[:3]}"
                )
        want = g.state(layer, at=at)
        # independent of the adapter: decode's own layout (decode_ref): S via the tilize_head inverse, conv via
        # conv_record_channels, version 0 records (the two copies are byte-identical, checked above)
        s_id, conv_id = (c for c, w in enumerate(G.configs) if w["snapshot"])
        s_ref, conv_ref = DR.state_from_records(
            lambda h: read(s_id, h * DR.S_STRIDE), lambda r: read(conv_id, r * DR.CONV_STRIDE)
        )
        for name, ref in (("gdp_state", s_ref), ("conv_state", conv_ref)):
            sub = []
            p = C.check_pcc(sub, f"runner_state_ref_{case}_{name}_L{layer:02d}", torch.from_numpy(ref), want[name],
                            G.state_thr)
            pccs.append(p)
            fails += [f"{case} slot {slot}: decode_ref {name}: {f}" for f in sub]
        got = decode(table, read, slot, layer)
        for name in C.FIXED_NAMES:
            if name not in got:
                fails.append(f"{case}: adapter.snapshot_state(..., layer {layer}) has no {name}")
                continue
            sub = []
            p = C.check_pcc(sub, f"runner_state_{case}_{name}_L{layer:02d}", got[name], want[name], G.state_thr)
            pccs.append(p)
            fails += [f"{case} slot {slot}: {f}" for f in sub]


@pytest.mark.parametrize(
    "mesh_device",
    [None] if impl_mode() != "device" else ["subprocess"],
    ids=["nodevice" if impl_mode() != "device" else "x".join(map(str, s.mesh))],
)
@device_timeout(s)
def test_runner_contract(mesh_device):
    """mesh_device is a label here: the runner subprocess opens the mesh, this process never does."""
    if mesh_device is None:
        pytest.skip("CPU proof mode: no mesh, the runner is not started")
    from models.demos.common.prefill.adapter import ADAPTER_PATHS, get_adapter

    if MODEL not in ADAPTER_PATHS:
        C.not_built(f"no prefill adapter {MODEL!r} in ADAPTER_PATHS (models/demos/common/prefill/adapter.py)")
    try:
        adapter = get_adapter(MODEL)
    except Exception as e:  # noqa: BLE001
        C.not_built(f"adapter {MODEL!r} does not import: {type(e).__name__}: {e}")
    ids = getattr(adapter, "kv_slot_layer_ids", lambda n: None)(len(G.layers))
    if ids is not None and sorted(ids) != G.layers:
        pytest.fail(
            f"adapter.kv_slot_layer_ids({len(G.layers)}) = {ids}; this runner acks every served layer "
            f"{G.layers} (GDP layers write state too): return None or every layer",
            pytrace=False,
        )
    served = list(range(G.layers[0], G.layers[0] + len(G.layers)))
    assert G.layers == served and G.layers[0] == 0, f"the runner serves layers 0..N-1, the spec selects {G.layers}"

    kind, build, why = DE.feeder(s)
    if kind is None:
        pytest.fail(f"no feeder: {why}", pytrace=False)
    print(
        f"feeder: {build.describe() if build else f'server-plan pusher in place of {DE.PRODUCER} ({why})'}", flush=True
    )
    metrics.record("runner_feeder_engine", int(kind == DE.ENGINE))
    tables, kdc = R.harness(DE.server_repo(s))

    turns, same_upto, rung, golden_at = scenario()
    g = C.golden(s, rung)
    tokens = g.tokens()
    golden_at = {n: (C.golden(s, name), at) for n, (name, at) in golden_at.items()}
    for n, (gg, _) in golden_at.items():
        if not np.array_equal(gg.tokens()[:n].numpy(), tokens[:n].numpy()):
            pytest.fail(f"golden {gg.dir} does not share the first {n} tokens of {rung}", pytrace=False)
    assert max(max(v) for v in turns.values()) <= g.seq, (turns, g.seq)
    requests = requests_of(turns, tokens)
    for r in requests:
        res = R.follow_up_resident(r["prev_len"], r["len"], KV_BLOCK) if r["prev_len"] else 0
        r["plan"] = R.chunk_plan(r["len"], res, G.chunk, G.max_seq)
        print(
            f"request {r['name']}: {r['len']} tokens, resident {res}, chunks {r['plan']}"
            + (" (last chunk pulled back)" if R.pulled_back(r["plan"]) else ""),
            flush=True,
        )
    if REUSE and not any(R.pulled_back(r["plan"]) for r in requests):
        pytest.fail("prefix reuse on, but no request's plan pulls its last chunk back", pytrace=False)
    if not REUSE:
        print(f"prefix reuse off: kv_block_size {KV_BLOCK} = max_seq, every request starts at 0", flush=True)

    sid = f"nemochonk_sc_{os.getpid()}"
    base = Path(os.environ.get("BRINGUP_SCRATCH_DIR") or tempfile.gettempdir())
    work = Path(tempfile.mkdtemp(prefix="runner_contract_", dir=base if base.is_dir() else None))
    table_path, dmap_path = work / "kv_table.pb", work / "device_map.json"
    os.environ["PREFILL_SP"] = str(G.sp)  # dgen_engine.send_shutdown shapes the sentinel with it
    print(
        f"runner: service {sid}, slots {SLOTS}, layers {G.layers} (DSA {G.dsa}, GDP {G.gdp}), completions per "
        f"chunk {N_ACK}, work dir {work}",
        flush=True,
    )
    runner = Proc(
        "runner",
        [sys.executable, "-m", "models.demos.common.prefill.runners.prefill_runner"],
        runner_env(sid, table_path, dmap_path),
        work / "runner.log",
        s.repo,
    )
    watch = Watch(runner, time.monotonic() + TIMEOUT_S)
    sentinel_sent, fails = False, []
    try:
        if kind == DE.ENGINE:
            done = feed_engine(build, watch, sid, requests, work)
        else:
            done = feed_server_plan(watch, sid, turns, tokens)
        for r in requests:
            info = done.get(r["name"], {})
            want_res = r["plan"][0][0] if r["prev_len"] else 0
            if info.get("done_position") != r["len"]:
                fails.append(f"{r['name']}: PREFILL_DONE at {info.get('done_position')}, prompt {r['len']}")
            if R.align_down(int(info.get("resident") or 0), C.RECORD) != want_res:
                fails.append(
                    f"{r['name']}: admitted with resident {info.get('resident')}, the server's rules give "
                    f"{want_res} (prefix reuse {'on' if REUSE else 'off'})"
                )
        finals = [(f"s{k}t{len(v) - 1}", v[-1]) for k, v in turns.items()]
        slots = [int(done[name]["slot"]) for name, _ in finals]
        if len(set(slots)) != len(slots):
            pytest.fail(
                f"the final requests {finals} landed on slots {slots}; the test needs them on distinct slots",
                pytrace=False,
            )

        watch.until(lambda: table_path.exists() and dmap_path.exists(), "waiting for the table and the device map")
        import ttnn

        table = ttnn.experimental.disaggregation.import_from_protobuf_file(str(table_path))
        kinds = check_table(table, adapter, tables, fails)
        if set(kinds) >= set(KINDS) and len(kinds["key"]) == len(kinds["value"]) == C.TILE_COLS:
            reader = kv_table.TableReader(table, read_device_map(dmap_path))
            dumps, state_pccs = [], []
            for (name, n), slot in zip(finals, slots):
                dumps.append(check_kv(reader, kdc, kinds, g, slot, n, work, name, fails))
                check_state(reader, adapter, table, golden_at, slot, n, name, fails, state_pccs)
            if state_pccs:
                metrics.record("runner_state_pcc_min", min(state_pccs))
            if reader.replica_mismatch:
                fails.append(
                    f"{len(reader.replica_mismatch)} records differ between the chips of their device group, "
                    f"e.g. {reader.replica_mismatch[:3]}"
                )
            bad = 0
            for kind_ in ("key", "value", "index"):
                name = KINDS[kind_]
                for c in kinds[kind_]:
                    if c in dumps[0] and c in dumps[1]:
                        r = kdc.compare(
                            dumps[0][c],
                            dumps[1][c],
                            method="bytecmp",
                            layers=G.dsa,
                            start=0,
                            end=same_upto,
                            dtype=G.dump_dtypes[name],
                            width=32 if kind_ != "index" else G.width[name],
                            storage="tile",
                        )
                        if r["status"] != "passed":
                            bad += 1
                            fails.append(
                                f"{name} (config {c}): the two final requests differ over [0, {same_upto}), "
                                f"computed from the same history: {r['findings'][:3]}"
                            )
            metrics.record("runner_bytecmp_failed", bad)
            print(
                f"{'ok  ' if not bad else 'FAIL'} byte-identical across slots over [0, {same_upto})"
                + (" (the reused prefix and the pulled-back overlap)" if REUSE else " (the shorter request)"),
                flush=True,
            )

        send_sentinel(sid, 120)
        sentinel_sent = True
        try:
            runner.p.wait(600)
        except subprocess.TimeoutExpired:
            fails.append("the runner did not exit within 600 s of the shutdown sentinel")
        if runner.p.returncode not in (None, 0):
            fails.append(f"the runner exited {runner.p.returncode} after the shutdown sentinel\n{runner.tail()}")
    finally:
        for p in watch.others:
            if p.alive():
                os.killpg(p.p.pid, signal.SIGKILL)  # the driver is host-only
        shutdown_runner(runner, sid, sentinel_sent)
    C.report("runner", fails)
