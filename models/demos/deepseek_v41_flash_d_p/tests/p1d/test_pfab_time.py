# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1D (pfab, 2026-12-02): the served prefill cost of P's layers 0-20 on a fabric (BRINGUP_FABRIC, e.g. FABRIC_1D_RING
vs the spec's FABRIC_2D_TORUS_XY). P serves eagerly (tt/perf_trace.py is a ceiling probe only: a chunk's trace is
start-specific), so the number is the synced eager wall of one chunk, as the server runs it: DECODER_SKIP=decode,
the chunk marked not-last (layers 0-19 in full, layer 20 its KV / index head only).

One model load; per start of PFAB_STARTS (default 5120,131072: a chunk after one chunk, and a chunk after a 128k
prefix; fresh state, random ids: the work does not depend on the values, as test_decoder_skip_time):
  * PFAB_RUNS (5) synced walls after one warm-up, each after model.steady_state(start) -> median;
  * one run under the real-time profiler (ops mode, a signpost per layer): device ns per layer and per op.
-> PFAB_OUT/pfab_time_<fabric>_p<start>.json {wall_ms, walls, kernel_ns (per section), op_ns (per section: rows)}.
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch
from loguru import logger

STARTS = [int(v) for v in os.environ.get("PFAB_STARTS", "5120,131072").split(",") if v.strip()]
RUNS = int(os.environ.get("PFAB_RUNS", "5"))
LAYERS = list(range(int(os.environ.get("PFAB_NLAYERS", "21"))))
OUT = os.environ.get("PFAB_OUT", "/tmp")
FAB = os.environ.get("BRINGUP_FABRIC", "spec")
PROF = os.environ.get("PFAB_PROF", "none")  # none | device | rt
LOOP = int(
    os.environ.get("PFAB_LOOP", "0")
)  # >0: then the PIPE pass that many more times, one PFAB_LOOP progress line each (relay-hang hunting)
PIPE = int(
    os.environ.get("PFAB_PIPE", "0")
)  # >0: also N consecutive chunks of one prompt, no syncs between (as the serve loop)


@pytest.fixture(autouse=True)
def _decode_skip(monkeypatch):
    monkeypatch.setenv("DS41_DECODER_SKIP", "decode")


from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec  # noqa: E402

S = spec()
pytestmark = device_timeout(S)


@mesh_parametrize
def test_pfab_time(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.common.bringup.testing import profiler
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    assert settings.get("DECODER_SKIP") == "decode"
    chunk = int(S.get("target.chunk"))
    # the weight cache in pfab's own dir (PFAB_ART): never the spec's shared NFS master (another user's) nor /scratch
    paths = S.data.setdefault("paths", {})
    paths.pop("tt_cache_shared", None)
    if os.environ.get("PFAB_ART"):
        paths["art"] = os.environ["PFAB_ART"]
    assert S.tt_cache_shared() is None
    logger.info(f"PFAB_TIME weight cache {S.tt_cache()}")
    S.data["target"]["seq"] = max(int(S.data["target"]["seq"]), max(STARTS) + max(PIPE, 1) * chunk)
    t0 = time.time()
    model = S.hooks().device_model(mesh_device, S, LAYERS, lm_head=False)
    logger.info(f"PFAB_TIME model {LAYERS[0]}..{LAYERS[-1]} loaded in {time.time() - t0:.1f} s, fabric {FAB}")
    g = torch.Generator().manual_seed(1234)
    os.makedirs(OUT, exist_ok=True)

    for start in STARTS:
        tokens = torch.randint(100, 120000, (chunk,), generator=g, dtype=torch.int64)
        state = model.new_state(start + chunk)

        def run_chunk(prof: bool):
            model.begin_chunk(tokens, start, last=False)
            if prof:
                profiler.set_layer(None)
                profiler.signpost("embed")
            h = model.embed(tokens)
            for i in LAYERS:
                if prof:
                    profiler.set_layer(i)
                    profiler.signpost("layer")
                h2 = model.layer(i, h, start, state)
                model.free(h)
                h = h2
            if prof:
                profiler.set_layer(None)
                profiler.signpost("end")
            model.free(h)

        walls = []
        for _ in range(RUNS + 1):
            model.steady_state(start)
            model.sync()
            tw = time.perf_counter()
            run_chunk(False)
            model.sync()
            walls.append(round((time.perf_counter() - tw) * 1e3, 2))
        walls = walls[1:]
        wall = sorted(walls)[len(walls) // 2]

        print(f"PFAB_TIME_WALL {FAB} p{start} wall_ms {wall} runs {walls}", flush=True)
        if PIPE > 0:  # the serve loop's shape: chunk after chunk of one prompt, host runs ahead, one sync at the end
            ptoks = torch.randint(100, 120000, (PIPE * chunk,), generator=g, dtype=torch.int64)
            for rep in range(
                2 + LOOP
            ):  # rep 0 warms every chunk's programs; rep 1 timed; then LOOP more (each a request)
                pst = model.new_state(start + PIPE * chunk)
                model.sync()
                tw = time.perf_counter()
                disp = []
                for k in range(PIPE):
                    s0 = start + k * chunk
                    t = ptoks[k * chunk : (k + 1) * chunk]
                    td = time.perf_counter()
                    model.begin_chunk(t, s0, last=False)
                    h = model.embed(t)
                    for i in LAYERS:
                        h2 = model.layer(i, h, s0, pst)
                        model.free(h)
                        h = h2
                    model.free(h)
                    disp.append(round((time.perf_counter() - td) * 1e3, 1))
                model.sync()
                ms = (time.perf_counter() - tw) * 1e3
                if rep < 2:
                    tot = ms
                else:
                    print(f"PFAB_LOOP {rep - 1} of {LOOP} p{start} ms {ms:.1f}", flush=True)
                pst.free()
            print(
                f"PFAB_TIME_PIPE {FAB} p{start} chunks {PIPE} ms_per_chunk {tot / PIPE:.2f} host_dispatch_ms {disp}",
                flush=True,
            )
        rec = {"fabric": FAB, "start": start, "chunk": chunk, "layers": LAYERS, "wall_ms": wall, "walls": walls}
        if (
            PROF != "none"
        ):  # rt: the program real-time profiler (must be active on the mesh); device: TT_METAL_DEVICE_PROFILER=1 etc.
            model.steady_state(start)
            model.sync()
            profiler.enable(mesh_device, ops=True, rt=PROF == "rt")
            try:
                run_chunk(True)
                if PROF == "rt":
                    profiler.finish_rt()
                r = profiler.result()
            finally:
                profiler.disable()
            dev = {k: v / 1e3 for k, v in r["kernel_ns"].items()}  # us per section (slowest chip)
            rec.update(kernel_us=dev, op_ns=r.get("op_ns", {}), profiler=PROF)
            print(
                f"PFAB_TIME_DEVICE {FAB} p{start} device_ms {sum(v for k, v in dev.items() if k != 'end') / 1e3:.2f}",
                flush=True,
            )
        path = os.path.join(OUT, f"pfab_time_{FAB}_p{start}_{PROF}.json")
        json.dump(rec, open(path, "w"))
        logger.info(f"PFAB_TIME {FAB} start {start} -> {path}")
        state.free()
