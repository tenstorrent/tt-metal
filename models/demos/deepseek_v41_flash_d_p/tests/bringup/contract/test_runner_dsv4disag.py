# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DG.1 (OWNER 2026-12-02): the runner contract under tt-d-gen jazpur/dsv4-disag's engine WITH its DeepSeek-V4.1
settings: replay_window 128, handoff_tail 128, prefill_token_window 3, kv_block_size 64 (tt-d-gen 05e483801:
engine/include/engine/runtime/types.hpp:235-243, pipeline_config.hpp:67-68; RuntimeConfig fields set by
dgen_driver_cfg.py around the shared driver). test_runner_contract.py (frozen) runs the same requests with the
engine's defaults (12-byte records, no replay); this file is its replay twin.

What the engine then does (read from dsv4-disag, checked here against what the runner was handed):
  - every H2D record is 7 words: {slot, actual_start, actual_end, cached_prefix} (PrefillReplayMetadata,
    pipeline_types.hpp:58-63) + the 3 prompt ids before actual_start, PAD_ID below 0 (prefill_wire.hpp:52-75);
    the runner runs with PREFILL_CACHED_PREFIX=1 / PREFILL_TOKEN_WINDOW=3 (prefill_chunk.py) and hands the model
    global_write_start = cached_prefix and prev_token_ids = the window (adapter.prefill_chunk)
  - a follow-up that hits a cached prefix P forwards from P - 128 (backend_runtime.hpp:279-286 replay start) with
    cached_prefix P on every chunk of the request: a2 = (2368, 7488) and the pulled-back (5120, 10240), cached 2496
    (galaxy_8x4, chunk 5120, max_seq 10240)
  - the model runs DS41_DECODER_SKIP=decode (the served mode: a chunk starting below its global_write_start is an
    encoder replay, P.51; DECODER_SKIP=off refuses one), so layers 20-39's window snapshots are never written
    (DS41-240) and are not checked; every history config and layers 0-19's snapshots are.
Checks: the engine's requests (PREFILL_DONE at the prompt, a2 a remount of a's slot at 2496, b cold on the other
slot), each slot's chunks = the replay plan, every chunk's header fields as the model received them (prev ids = the
golden prompt's, global_write_start = the cached prefix), then test_runner_contract's table / replica / KV checks
(kv_checks: final caches vs golden, the reused prefix [0, 2496) byte-identical after a2, the snapshots at cap).
LOCAL_PREFIX mode (the shared driver admits plain requests): prefill computes to the prompt end; PD_DISAGG's cut at
decode_prompt_start (types.hpp:113-116) is the same model path with an earlier actual_end (test_adapter_acks'
DECODER_SKIP=decode requests cover it).

    PYTHONPATH=$PWD BRINGUP_SERVER_REPO=/scratch/$USER/tt-d-gen-dsv4disag scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/bringup/contract/test_runner_dsv4disag.py
(direct, not through the resident runner: the runner under test is its own process that opens the mesh.)
"""

import functools
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from models.demos.common.bringup.testing.harness import device_timeout, impl_mode, spec
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import test_runner_contract as TR

S = spec()
pytestmark = device_timeout(S)
HERE = Path(__file__).resolve().parent
MOD = "models.demos.deepseek_v41_flash_d_p.tests.bringup.contract.test_runner_dsv4disag"  # (-m entry points)
REPLAY_WINDOW, HANDOFF_TAIL, TOKEN_WINDOW = 128, 128, 3
ENGINE_RUNTIME = {"replay_window": REPLAY_WINDOW, "handoff_tail": HANDOFF_TAIL, "prefill_token_window": TOKEN_WINDOW}
PAD_ID = 0xFFFFFFFF
T1, B = TR.T1, TR.B
ENGINE_CASE = TR.ENGINE_CASE  # a (T1 cold), a2 (MAX_SEQ after a: a prefix hit on slot a), b (B cold)
A2_RES = R.follow_up_resident(T1, R.MAX_SEQ)  # the cached prefix the engine reports for a2
A2_START = max(0, A2_RES - REPLAY_WINDOW)  # backend_runtime.hpp:285: the replay starts replay_window early


def replay_plan(prompt_len: int, cached: int) -> list[tuple]:
    """(actual_start, actual_end) of a request whose cached prefix is ``cached`` (0: cold): server_rules.chunk_plan
    from the replay start (prefill_writer.cpp:194-204: lo = align_down_to_tile(prompt_start) + k chunk, the last chunk
    pulled back to max_seq - chunk)."""
    return R.chunk_plan(prompt_len, max(0, cached - REPLAY_WINDOW) if cached else 0)


A2_PLAN = replay_plan(R.MAX_SEQ, A2_RES)
SNAPSHOTS = {  # taken by the runner right before the named chunk runs, on that chunk's slot
    "snap_s0_t0": {"before": list(A2_PLAN[0]), "lo": 0, "hi": T1},
    "snap_overlap": {"before": list(A2_PLAN[-1]), "lo": A2_PLAN[-1][0], "hi": A2_PLAN[-2][1]},
}


def log(msg: str) -> None:
    print(f"[runner dsv4-disag] {msg}", flush=True)


# ------------------------------------------------------------------------------------------- the runner process
def runner_main(out: str) -> int:
    """The runner process: runner_case.main with every prefill_chunk's header kwargs recorded in <out>/headers.jsonl."""
    from models.demos.common.prefill.runners import prefill_runner as PR
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import runner_case

    path = Path(out) / "headers.jsonl"
    build = PR.ADAPTER.build_runtime

    def recording_build(**kw):
        rt = build(**kw)
        chunk = rt.prefill_chunk

        @functools.wraps(chunk)
        def recorded(inp, kv, *a, slot_id, actual_start, actual_end, **k):
            rec = dict(slot=int(slot_id), start=int(actual_start), end=int(actual_end))
            prev = k.get("prev_token_ids")
            rec["prev_token_ids"] = None if prev is None else [int(x) & 0xFFFFFFFF for x in prev]
            gws = k.get("global_write_start")
            rec["global_write_start"] = None if gws is None else int(gws)
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            return chunk(inp, kv, *a, slot_id=slot_id, actual_start=actual_start, actual_end=actual_end, **k)

        rt.prefill_chunk = recorded
        return rt

    PR.ADAPTER.build_runtime = recording_build
    return runner_case.main(out)


def send_shutdown(service_id: str) -> None:
    """The runner's shutdown sentinel with the engine's record layout (every metadata word -1: 7 words here; the
    shared dgen_engine.send_shutdown sends the 12-byte one)."""
    import numpy as np

    import ttnn
    from models.demos.common.prefill.prefill_chunk import SHUTDOWN_WORD, sentinel_metadata

    svc = ttnn.H2DStreamService.connect(service_id, timeout_ms=60000)
    sp = int(os.environ.get("PREFILL_SP", "1"))
    payload = np.ones(svc.payload_size_bytes() // 4, dtype=np.uint32).reshape(sp, 1, -1)
    meta = sentinel_metadata(SHUTDOWN_WORD, 1, token_window=TOKEN_WINDOW, cached_prefix=True)
    svc.forward_to_tensor_bytes(payload, metadata=meta)
    svc.barrier()
    print(f"[dsv4-disag shutdown] sentinel ({len(meta)} B of -1) sent to {service_id!r}", flush=True)


# ------------------------------------------------------------------------------------------- the parent side
def engine_feeder(out: Path, env: dict, requests: list[dict]) -> str:
    """tt-d-gen's engine with ENGINE_RUNTIME as the feeder (dgen_driver_cfg.py around the shared driver), then this
    file's shutdown sentinel. Fails without a build: this test exists for the engine."""
    from models.demos.common.bringup.testing import dgen_engine as D

    os.environ.setdefault("BRINGUP_SERVER_REPO", str(R.server_repo()))
    build, why = D.find_build(S)
    if build is None:
        pytest.fail(f"no tt-d-gen engine build ({why}); BRINGUP_SERVER_REPO={os.environ.get('BRINGUP_SERVER_REPO')}")
    sid = env["PREFILL_H2D_SERVICE_ID"]
    plan = {
        "service_id": sid,
        "ack_shm_name": D.ack_shm_name(sid),
        "chunk_size": R.CHUNK,
        "layers_per_chunk": int(env["PREFILL_NUM_LAYERS"]),
        "sp_factor": R.SP,
        "max_slots": TR.NUM_USERS,
        "max_seq_len": R.MAX_SEQ,
        "kv_block_size": R.KV_BLOCK,
        "connect_timeout_ms": 1800000,
        "run_timeout_s": TR.CHILD_TIMEOUT_S,
        "stall_s": TR.STALL_S,
        "requests": requests,
        "driver": str(D.DRIVER),
        "runtime": ENGINE_RUNTIME,
    }
    (out / "engine_plan.json").write_text(json.dumps(plan))
    argv = build.argv(str(out / "engine_plan.json"), str(out / "engine.json"))
    assert argv[-3] == str(D.DRIVER), argv[-4:]
    argv[-3] = str(HERE / "dgen_driver_cfg.py")
    drv = " ".join(shlex.quote(a) for a in argv)
    snd = " ".join(shlex.quote(a) for a in (sys.executable, "-m", MOD, "shutdown", sid))
    q = shlex.quote(str(out / "feeder.rc"))
    cmd = ["/bin/sh", "-c", f"{drv}; rc=$?; if [ $rc -eq 0 ]; then {snd}; rc=$?; fi; echo $rc > {q}"]
    env["DS41_CONTRACT_FEEDER_CMD"] = json.dumps(cmd)
    env["DS41_CONTRACT_SNAPSHOTS"] = json.dumps(SNAPSHOTS)
    return build.describe() + f" with {ENGINE_RUNTIME}"


def run_child(out: Path, env: dict, log_path: Path):
    """test_runner_contract.run_child with this file's runner process (header recording) instead of runner_case."""
    orig = subprocess.Popen

    def popen(args, *a, **k):
        if list(args[-2:]) == ["models.demos.deepseek_v41_flash_d_p.tests.bringup.contract.runner_case", str(out)]:
            args = list(args[:-2]) + [MOD, "runner", str(out)]
        return orig(args, *a, **k)

    TR.subprocess.Popen = popen
    try:
        return TR.run_child(out, env, log_path)
    finally:
        TR.subprocess.Popen = orig


def header_checks(out: Path, toks: list[int], slot: dict) -> list[str]:
    """Every chunk's header fields as the model received them: prev_token_ids = the prompt's 3 ids before the start
    (PAD_ID below 0), global_write_start = the request's cached prefix (0 cold, A2_RES for a2)."""
    fails = []
    recs = [json.loads(x) for x in (out / "headers.jsonl").read_text().splitlines() if x.strip()]
    if not recs:
        return ["no chunk headers recorded"]
    for r in recs:
        s = r["start"]
        want_prev = [PAD_ID] * max(0, TOKEN_WINDOW - s) + [int(t) for t in toks[max(0, s - TOKEN_WINDOW) : s]]
        if r["prev_token_ids"] != want_prev:
            fails.append(f"chunk {r}: prev_token_ids {r['prev_token_ids']}, the prompt's {want_prev}")
        a2 = r["slot"] == slot["a"] and (s, r["end"]) in A2_PLAN
        want_ws = A2_RES if a2 else 0
        if r["global_write_start"] != want_ws:
            fails.append(f"chunk {r}: global_write_start {r['global_write_start']}, the cached prefix {want_ws}")
    log(f"headers: {len(recs)} chunks, e.g. {recs[0]} ... {recs[-1]}")
    return fails


def engine_checks(res: dict, ej: dict, out: Path) -> tuple[list[str], dict]:
    fails = []
    rq = ej.get("requests", {})
    slot = {n: rq.get(n, {}).get("slot") for n, _, _ in ENGINE_CASE}
    for n, length, _ in ENGINE_CASE:
        if rq.get(n, {}).get("done_position") != length:
            fails.append(f"request {n}: PREFILL_DONE at {rq.get(n, {}).get('done_position')}, prompt {length}")
    a2 = rq.get("a2", {})
    if a2.get("slot") != slot["a"] or a2.get("resident") != A2_RES:
        fails.append(f"a2: slot {a2.get('slot')} resident {a2.get('resident')}, expected slot {slot['a']} at {A2_RES}")
    if rq.get("b", {}).get("resident") != 0 or slot["b"] == slot["a"]:
        fails.append(f"b: slot {slot['b']} resident {rq.get('b', {}).get('resident')}, expected cold on another slot")
    chunks = res.get("chunks", [])
    for sl, plan in ((slot["a"], replay_plan(T1, 0) + A2_PLAN), (slot["b"], replay_plan(B, 0))):
        got = [(c[1], c[2]) for c in chunks if c[0] == sl]
        if got != plan:
            fails.append(f"slot {sl}: runner got chunks {got}, the replay plan is {plan}")
    elog = (out / "engine.log").read_text(errors="replace") if (out / "engine.log").exists() else ""
    for bad in ("unretired layer-ack", "stranded layer-ack"):
        if bad in elog:
            fails.append(f"engine.log reports {bad!r}")
    log(f"engine: slots {slot}, a2 resident {a2.get('resident')}, chunk order {[tuple(c) for c in chunks]}")
    return fails, slot


def test_runner_dsv4disag(tmp_path, monkeypatch):
    if impl_mode() != "device":
        pytest.skip("device test")
    if os.environ.get("UP_FRONT_COLLECT") == "1":
        pytest.skip("precompile pass: the runner subprocess needs the chips; runs in the real pass only")
    R.self_check()
    R.harness()
    layers = C.served_prefix()
    gk = C.GoldenKV()
    out = tmp_path
    env = TR.runner_env(out, gk.g.dir, len(layers), TR.NUM_USERS)
    env.update(PREFILL_TOKEN_WINDOW=str(TOKEN_WINDOW), PREFILL_CACHED_PREFIX="1", DS41_DECODER_SKIP="decode")
    toks = [int(t) for t in gk.tokens().tolist()]
    reqs = [{"name": n, "token_ids": toks[:length], "after": after} for n, length, after in ENGINE_CASE]
    feeder = engine_feeder(out, env, reqs)
    log(f"feeder: {feeder}; layers {layers}; a2 plan {A2_PLAN} (cached {A2_RES})")
    rc, why = run_child(out, env, out / "runner.log")
    res, _, ej = TR.child_outcome(out, env, rc, why, feeder)

    fails, slot = engine_checks(res, ej, out)
    fails += header_checks(out, toks, slot)
    fails += [f"table: {x}" for x in C.table_rules(str(out / "table.pb"), layers, TR.NUM_USERS)]
    if res.get("replica_mismatch"):
        fails.append(f"final: device-group replicas hold different bytes at {res['replica_mismatch'][:4]}")
    # DECODER_SKIP=decode: layers 20-39's window snapshots are never written (DS41-240); every other config checked
    enc = [i for i in layers if i < 20]
    served = C.served_configs

    def encoder_snapshots(ls):
        return [dict(c, layers=[i for i in c["layers"] if i in enc]) if c.get("snapshot") else c for c in served(ls)]

    monkeypatch.setattr(C, "served_configs", encoder_snapshots)
    fails += TR.kv_checks(
        out, res, layers, slot["a"], T1, R.MAX_SEQ, res.get("snapshots", {}), SNAPSHOTS["snap_overlap"]
    )
    log(f"{len(fails)} failures; feeder {feeder}")
    assert not fails, f"[{feeder}]\n" + "\n".join(fails[:60])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "runner":
        sys.exit(runner_main(sys.argv[2]))
    if len(sys.argv) == 3 and sys.argv[1] == "shutdown":
        send_shutdown(sys.argv[2])
        sys.exit(0)
    sys.exit("usage: python -m <this module> runner <out> | shutdown <service_id>")
