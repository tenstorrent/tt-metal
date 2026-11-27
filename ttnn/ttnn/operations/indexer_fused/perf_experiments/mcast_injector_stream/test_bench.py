# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""scripts/run_safe_pytest.sh <this file> -s   (MCS_CONFIGS=name,name ... selects configs; MCS_CALLS=3)

Every config is first run in verify mode (every receiver dumps every block; bit-exact check), then timed: one warm
call, then MCS_CALLS profiled calls, DEVICE KERNEL DURATION [ns] median."""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import statistics

import pytest
import ttnn
from loguru import logger

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

NO = dict(wqb=False, hidden=False)
N_Q = KT = bench.KT_Q // bench.KB_Q


def raw(S, D, L, trid=True, **kw):
    return dict(S=S, D=D, L=L, trid=trid, **kw)


def rawkw(Sk, Sp, Dk, Dp, L, trid=True, **kw):
    return dict(Sk=Sk, Sp=Sp, Dk=Dk, Dp=Dp, L=L, trid=trid, **kw)


QR = {
    "base": "base",
    "raw_base": raw(2, 2, 0, trid=False),  # the op's schedule on the raw pipe
    "trid2": raw(2, 2, 0),  # (a) per-slot trid barriers
    "stage_all": raw(N_Q, 2, 0),  # (b) whole channel staged on the sender
    "credit": raw(N_Q, 2, 1),  # ack one round ahead
    "credit3": raw(N_Q, 3, 2),  # 3 landing slots, ack two ahead
    "resident": raw(N_Q, N_Q, N_Q - 1),  # (c) every round resident on the receivers: one credit burst at the start
    "credit_s2": raw(2, 2, 1),  # credit ahead with the op's sender staging
    "trid3": raw(3, 2, 0),
    "trid4": raw(4, 2, 0),
    "credit_s3": raw(3, 2, 1),
    "credit3_s3": raw(3, 3, 2),
    "resident_s2": raw(2, N_Q, N_Q - 1),
    "resident_s4": raw(4, N_Q, N_Q - 1),
    "split_hs": raw(2, 2, 0, split=True),
    "split_credit": raw(2, 2, 1, split=True),
    "split_credit_s3": raw(3, 2, 1, split=True),
    "split_credit_s4": raw(4, 2, 1, split=True),
    "split_credit3_s3": raw(3, 3, 2, split=True),
    "split_resident": raw(4, N_Q, N_Q - 1, split=True),
    "r0_trid2": raw(2, 2, 0, rnoc=0),
    "r0_credit": raw(N_Q, 2, 1, rnoc=0),
    "r0_credit_s2": raw(2, 2, 1, rnoc=0),
    "r0_credit_s4": raw(4, 2, 1, rnoc=0),
    "r0_credit3": raw(N_Q, 3, 2, rnoc=0),
    "r0_resident": raw(N_Q, N_Q, N_Q - 1, rnoc=0),
}
KW = {
    "base": "base",
    "raw_base": rawkw(2, 4, 2, 4, 0, trid=False, pf_wp=2),
    "stage_all": rawkw(4, 4, 2, 4, 0),
    "credit": rawkw(4, 4, 2, 4, 1),
    "resident": rawkw(4, 4, 4, 4, 7),
    "split_hs": rawkw(3, 3, 2, 4, 0, split=True),
    "split_credit": rawkw(3, 3, 2, 4, 1, split=True),
    "split_credit_l3": rawkw(3, 3, 2, 4, 3, split=True),
    "split_credit_dk3": rawkw(3, 3, 3, 4, 2, split=True),
}

CONFIGS = {}
for _n, _v in QR.items():
    CONFIGS[f"qr_{_n}"] = dict(qr=_v, **NO)
    CONFIGS[f"qr_{_n}_wqb"] = dict(qr=_v, wqb=True, hidden=False)
    CONFIGS[f"qr_{_n}_wqb_d1300"] = dict(qr=_v, wqb=True, hidden=False, delay_q=1750)
CONFIGS["wqb_only"] = dict(qr=raw(2, 2, 0), skip_qr_recv=True, wqb=True, hidden=False)
CONFIGS["wqb_only_d1300"] = dict(qr=raw(2, 2, 0), skip_qr_recv=True, wqb=True, hidden=False, delay_q=1750)
CONFIGS["qr_noread_credit_wqb"] = dict(qr=raw(2, 2, 1), noread=True, wqb=True, hidden=False)
CONFIGS["qr_noread_hs"] = dict(qr=raw(2, 2, 0), noread=True, **NO)
CONFIGS["qr_noread_credit"] = dict(qr=raw(2, 2, 1), noread=True, **NO)
CONFIGS["qr_noread_resident"] = dict(qr=raw(2, N_Q, N_Q - 1), noread=True, **NO)
for _n, _d, _r in ((1, 2, 1), (1, 12, 1), (1, 12, 0), (2, 6, 1), (4, 3, 1), (6, 2, 1)):
    CONFIGS[f"ro_{_n}x{_d}_n{_r}"] = dict(read_only=(_n, _d, _r), noread=True, **NO)
for _n, _v in KW.items():
    CONFIGS[f"kw_{_n}"] = dict(kw=_v, **NO)
    CONFIGS[f"kw_{_n}_hid"] = dict(kw=_v, wqb=False, hidden=True)
for _n in QR:
    for _m in KW:
        CONFIGS[f"both_{_n}_{_m}"] = dict(qr=QR[_n], kw=KW[_m], wqb=True, hidden=True)

SELECTED = [c for c in os.environ.get("MCS_CONFIGS", "qr_base,qr_raw_base").split(",") if c]
CALLS = int(os.environ.get("MCS_CALLS", "3"))
RESULTS = {}


def _durations(dev):
    ttnn.ReadDeviceProfiler(dev)
    out = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in programs:
            r = (getattr(p, "program_analyses_results", None) or {}).get("DEVICE KERNEL DURATION [ns]")
            if r is not None:
                out.append(float(r.duration))
    return out


def _one(device, geo, t, name):
    cfg = CONFIGS[name]
    if not cfg.get("noread") and not cfg.get("skip_qr_recv"):
        bench.run(device, t, bench.build(device, geo, t, {**cfg, "verify": True}))
        ttnn.synchronize_device(device)
        errs = bench.check(t, geo, cfg)
        if errs:
            return errs
    prog = bench.build(device, geo, t, cfg)
    bench.run(device, t, prog)
    ttnn.synchronize_device(device)
    _durations(device)
    for _ in range(CALLS):
        bench.run(device, t, prog)
    ttnn.synchronize_device(device)
    d = _durations(device)
    med = statistics.median(d)
    RESULTS[name] = (med, d)
    print(f"MCS_RESULT {name:32s} {med:9.0f} ns  {[round(x) for x in d]}", flush=True)
    return []


def test_stream(device):
    geo = bench.Geo(device)
    t = bench.make_tensors(device, geo)
    bad = {}
    for name in SELECTED:
        errs = _one(device, geo, t, name)
        if errs:
            print(f"MCS_WRONG {name}: {errs}", flush=True)
            bad[name] = errs
    for n, (med, d) in RESULTS.items():
        print(f"MCS_SUMMARY {n:32s} {med:9.0f} ns")
    assert not bad, bad
