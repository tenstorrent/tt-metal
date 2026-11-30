# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Producer side of the GLM53F_EXPORT_DEFER A/B (tt-blaze G53F-0326 follow-up). Drives the REAL prefill runner (launched
with GLM53F_EXPORT_DEFER=1 GLM53F_EXPORT_DEFER_SWITCH=<file>) the way tt-d-gen's prefill worker does: a prompt's chunks
go into the H2D service back to back with MARKED headers (bit 29 on every chunk, bit 30 on the last: tt-d-gen
mark_last_chunk), the next prompt only after every layer ack of this one (46 per chunk). Before each prompt it writes the
arm into the switch file, which the runner reads at the prompt's first chunk:

    sync [digest]   today's synchronous export (runtime._export), unchanged code
    0 [digest]      the split export, every finish at once (no overlap)
    hold [digest]   GLM53F_EXPORT_DEFER: a full mid-burst chunk's pack + write + acks after the next chunk's dispatch

Phases (AB_PHASES, default D,T,S):
  D  bytes: P8 / P1 / P2 each in sync, 0, hold, sync with GLM53F_EXPORT_DIGEST (crc32 of every byte the export writes);
     needs the runner WITHOUT prefix reuse (GLM53F_PREFIX_REUSE=0), else a repeated prompt is skipped / restored
  T  timing: AB_ROUNDS rounds of P16 / P8 / P1 / P3, arms sync and hold interleaved (order alternates per round); with
     AB_DISTINCT=1 every prompt draws fresh token ids (for a runner WITH prefix reuse / the host store)
  A  an aborted burst: 3 chunks of P8 (no last chunk) in hold, then P3 -- must not hang (the socket guard drains)
  S  the SHUTDOWN sentinel

    env: the runner's PREFILL_* (PREFILL_CHUNK_SIZE, PREFILL_H2D_SERVICE_ID, ...), AB_SWITCH, AB_OUT, AB_RUNNER_LOG
"""

from __future__ import annotations

import json
import os
import re
import statistics as st
import struct
import sys
import time

import numpy as np

import ttnn
from models.demos.common.prefill.runners import prefill_producer as pp

ACKS = 46  # 45 decoder layers + the MTP row
C = pp.CHUNK_SIZE
MARKED, LAST = 1 << 29, 1 << 30
OUT = os.environ.get("AB_OUT", ".")
SWITCH = os.environ["AB_SWITCH"]
RUNNER_LOG = os.environ["AB_RUNNER_LOG"]
ROUNDS = int(os.environ.get("AB_ROUNDS", "5"))
DISTINCT = os.environ.get("AB_DISTINCT", "0") == "1"
PHASES = os.environ.get("AB_PHASES", "D,T,S").split(",")
PROMPTS = {"P16": 16 * C + 777, "P8": 8 * C, "P1": 3 * C + 5000, "P2": 3 * C, "P3": 4092}
RNG = np.random.default_rng(326)
POOL = RNG.integers(1000, 150000, size=17 * C).tolist()


def log(msg: str) -> None:
    print(f"[ab] {time.strftime('%H:%M:%S')} {msg}", flush=True)


service = ttnn.H2DStreamService.connect(os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill"), timeout_ms=120000)
PAYLOAD = service.payload_size_bytes()
ack_channel = pp._connect_layer_ack_channel(120)
assert ack_channel is not None, "no layer-ack channel"
acked = 0


def set_arm(arm: str) -> None:
    with open(SWITCH + ".tmp", "w") as f:
        f.write(arm + "\n")
    os.replace(SWITCH + ".tmp", SWITCH)


def push(pool, start: int, end: int, last: bool) -> None:
    toks = pool[start:end] + [1] * (C - (end - start))
    word = MARKED | (LAST if last else 0)
    pp._push(
        service, PAYLOAD, pp._h2d_rows(toks, start if end > start else 0), None, struct.pack("<3i", word, start, end)
    )


def wait_acks(target: int, timeout_s: float, marks: dict) -> bool:
    global acked
    t0 = time.perf_counter()
    while acked < target:
        n = ack_channel.try_consume_all()
        if n:
            acked += n
            now = time.perf_counter()
            for k in marks:
                if marks[k] is None and acked >= k:
                    marks[k] = now
        elif time.perf_counter() - t0 > timeout_s:
            return False
        else:
            time.sleep(0.0005)
    return True


def run_prompt(tag: str, name: str, arm: str, *, abort_after: int | None = None, timeout_s: float = 300.0) -> dict:
    S = PROMPTS[name]
    pool = RNG.integers(1000, 150000, size=S + C).tolist() if DISTINCT else POOL
    parts = [(s, min(S, s + C)) for s in range(0, S, C)]
    if abort_after is not None:
        parts = parts[:abort_after]
    set_arm(arm)
    base = acked
    marks = {base + (k + 1) * ACKS: None for k in range(len(parts))}
    t0 = time.perf_counter()
    for k, (s, e) in enumerate(parts):
        push(pool, s, e, last=abort_after is None and k == len(parts) - 1)
    ok = wait_acks(base + len(parts) * ACKS, timeout_s, marks)
    done = [None if v is None else round(v - t0, 4) for v in marks.values()]
    r = dict(
        tag=tag,
        prompt=name,
        tokens=S,
        arm=arm,
        chunks=len(parts),
        ok=ok,
        acks=acked - base,
        chunk_acked_s=done,
        wall_to_last_ack_s=done[-1],
    )
    log(
        f"{tag} {name} ({len(parts)} chunk(s)) {arm}: {'ok' if ok else 'HUNG'} wall {r['wall_to_last_ack_s']} s, acks at {done}"
    )
    return r


def digests() -> list:
    """Per prompt (in order): its arm and the crc32 of every exported chunk, from the runner log."""
    out, cur = [], None
    sw = re.compile(r"defer switch: prompt at chunk \d+ mode (.*)$")
    ex = re.compile(r"\[glm53f-export\] chunk \[(\d+), (\d+)\) exported in .*crc32 ([0-9a-f]{8})")
    with open(RUNNER_LOG, errors="replace") as f:
        for line in f:
            m = sw.search(line)
            if m:
                cur = {"mode": m.group(1).strip(), "crc": []}
                out.append(cur)
            elif cur is not None and (m := ex.search(line)):
                cur["crc"].append((int(m.group(1)), int(m.group(2)), m.group(3)))
    return out


def main() -> int:
    results = []
    log(f"attached: payload {PAYLOAD} B, chunk {C}, phases {PHASES}, rounds {ROUNDS}, distinct ids {DISTINCT}")
    for arm in ("sync", "hold"):
        results.append(run_prompt("warm", "P3", arm))
    if "D" in PHASES:
        for name in ("P8", "P1", "P2"):
            for arm in ("sync", "0", "hold", "sync"):
                results.append(run_prompt("D", name, arm + " digest"))
    if "T" in PHASES:
        for rnd in range(ROUNDS):
            for name in ("P16", "P8", "P1", "P3"):
                for arm in ("sync", "hold") if rnd % 2 == 0 else ("hold", "sync"):
                    results.append(run_prompt(f"T{rnd}", name, arm))
    if "A" in PHASES:
        results.append(run_prompt("A", "P8", "hold", abort_after=3, timeout_s=120.0))
        results.append(run_prompt("A", "P3", "hold"))
    # summary: wall to the last ack and the mid-burst ack interval (chunk k-1 -> k acked, k < last), per prompt x arm
    rows = []
    for name in PROMPTS:
        for arm in ("sync", "hold"):
            xs = [
                r for r in results if r["tag"].startswith("T") and r["prompt"] == name and r["arm"] == arm and r["ok"]
            ]
            if not xs:
                continue
            mids = [b - a for r in xs for a, b in zip(r["chunk_acked_s"][:-2], r["chunk_acked_s"][1:-1])]
            rows.append(
                dict(
                    prompt=name,
                    arm=arm,
                    n=len(xs),
                    wall=st.median(r["wall_to_last_ack_s"] for r in xs),
                    mid=st.median(mids) if mids else None,
                    n_mid=len(mids),
                )
            )
    for r in rows:
        log(
            f"T {r['prompt']:4s} {r['arm']:4s} n={r['n']}: wall to last ack median {r['wall']:.3f} s, mid-burst chunk "
            f"interval median {r['mid'] if r['mid'] is None else round(r['mid'], 4)} s (n {r['n_mid']})"
        )
    if "S" in PHASES:
        set_arm("sync")
        pp._push(service, PAYLOAD, pp._h2d_rows([1] * C, 0), None, struct.pack("<3i", -1, -1, -1))
        log("SHUTDOWN sentinel sent")
        time.sleep(10)
    d = digests()
    ok_bytes = None
    if len(d) != len(results):
        log(f"WARNING: {len(d)} prompts in the runner log vs {len(results)} sent: the digest pairing is off")
    if "D" in PHASES and len(d) == len(results):
        by_prompt = {}
        for r, x in zip(results, d):  # one 'defer switch' line per prompt sent, in order
            if r["tag"] == "D":
                by_prompt.setdefault(r["prompt"], []).append((r["arm"], x["crc"]))
        ok_bytes = all(len({tuple(c) for _, c in v}) == 1 and all(c for _, c in v) for v in by_prompt.values())
        for name, v in by_prompt.items():
            same = len({tuple(c) for _, c in v}) == 1
            log(
                f"D {name}: {len(v)} runs x {len(v[0][1])} chunk crc32s {'EQUAL' if same else 'DIFFERENT'} across "
                f"{[a for a, _ in v]}"
            )
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"results": results, "summary": rows, "digests": d, "bytes_equal": ok_bytes}, f, indent=1)
    log(
        f"results -> {os.path.join(OUT, 'results.json')}; bytes equal: {ok_bytes}; hung: "
        f"{[(r['tag'], r['prompt'], r['arm']) for r in results if not r['ok']]}"
    )
    return 0 if all(r["ok"] for r in results) and ok_bytes is not False else 1


if __name__ == "__main__":
    sys.exit(main())
