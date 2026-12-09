#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Hang dump for the weight-streaming stream (WS_DBG builds): usage ws_hang_dump.py <map.json> <out prefix>.

Run it on a hang, before the reset, e.g. through run_safe_pytest.sh:
  WS_DBG=/tmp/ws_map.json SAFE_PYTEST_HANG_HOOK="python3 models/demos/weight_streaming/tools/ws_hang_dump.py \
      /tmp/ws_map.json /tmp/ws_hang" ./scripts/run_safe_pytest.sh ...

Reads, on every chip's stream cores (logical coordinates from the map stream.py writes under WS_DBG):
  - the 1 KB debug buffer (BRISC queue state words 0 .., NCRISC 128 ..; see STREAM_DBG in the kernels), twice ~1 s
    apart - a core whose iteration counters moved is still polling, one whose did not has left its loop
  - the protocol words: WARR, CRED, FREEW, scratch, h / x / landing flags and credits, HCONS
  - both NoCs' NIU status registers (64 words from NOC_STATUS(0): counters, outstanding requests a transaction id)
Writes <prefix>.json (everything) and <prefix>.txt (a summary of the groups still running), and prints the summary.
"""
import json
import sys
import time

from tt_umd import NocId
from ttexalens import tt_exalens_init
from ttexalens import tt_exalens_lib as lib
from ttexalens.coordinate import OnChipCoordinate

M = json.load(open(sys.argv[1]))
out = sys.argv[2]
A, D = M["addr"], M["dims"]
K, NS, NH, NCOL, NR, GC = (D[k] for k in ("K", "NS", "NH", "NCOL", "NR", "GC"))
for attempt in range(8):  # (at a hang the device's first reads can stall for a while: retry the init)
    try:
        ctx = tt_exalens_init.init_ttexalens(noc_id=NocId.NOC0)  # (NOC0: the h multicast and fabric share NOC1)
        break
    except Exception as e:
        print(f"wsdump: init attempt {attempt} failed: {str(e).splitlines()[0][:200]}", flush=True)
        time.sleep(1.0)
else:
    sys.exit("wsdump: no exalens context")


def rd(dev, loc, addr, n, noc=0):
    return lib.read_words_from_device(loc, addr, device_id=dev, word_count=n, context=ctx, noc_id=noc)


def w16(dev, loc, addr, n):  # n 16-B words -> their first uint32 each
    return rd(dev, loc, addr, 4 * n)[::4]


cores = []  # (chip rc, device, group, j, loc)
for chip in M["chips"]:
    dev = chip["device_id"]
    for grp in chip["groups"]:
        for j, lx, ly, nx, ny in grp["cores"]:
            cores.append((chip["rc"], dev, grp["g"], j, OnChipCoordinate.create(f"{lx},{ly}", device=ctx.devices[dev])))

t0 = time.time()
recs = []
for rc, dev, g, j, loc in cores:
    r = {"rc": rc, "dev": dev, "g": g, "j": j, "loc": loc.to_str("logical"), "noc0": loc.to_str("noc0")}
    try:
        r["dbg"] = rd(dev, loc, A["dbg"], 256)
        r["warr"] = w16(dev, loc, A["warr"], K)
        r["cred"] = w16(dev, loc, A["cred"], 2 * K)
        r["freew"] = w16(dev, loc, A["freew"], K)
        r["scr"] = w16(dev, loc, A["scr"], 20)
        r["hflags"] = w16(dev, loc, A["hflags"], NS * NH)
        r["hcolf"] = w16(dev, loc, A["hcolf"], NS * NCOL)
        r["hcred"] = w16(dev, loc, A["hcred"], 2 * NR)
        r["hcons"] = w16(dev, loc, A["hcons"], GC)
        r["xflags"] = w16(dev, loc, A["xflags"], D["x_ring"])
        r["xcred"] = w16(dev, loc, A["xcred"], NCOL)
        r["lflags"] = w16(dev, loc, A["lflags"], D["land_slots"] * NR)
        r["lcred"] = w16(dev, loc, A["lcred"], NR)
        r["niu"] = [rd(dev, loc, 0xFFB20000 + n * 0x10000 + 0x200, 64) for n in (0, 1)]
    except Exception as e:  # (keep going: one unreadable core must not lose the rest)
        r["err"] = str(e)[:300]
    recs.append(r)
t1 = time.time()
time.sleep(1.0)
for r, (rc, dev, g, j, loc) in zip(recs, cores):
    try:
        r["dbg2"] = rd(dev, loc, A["dbg"], 256)
    except Exception as e:
        r["err2"] = str(e)
# NOC1 reachability: one word read over NOC1 a core (a wedged NOC1 shows as errors / long reads)
for r, (rc, dev, g, j, loc) in zip(recs, cores):
    t = time.time()
    try:
        rd(dev, loc, A["dbg"], 1, noc=1)
        r["noc1"] = ["ok", round((time.time() - t) * 1e3, 2)]
    except Exception as e:
        r["noc1"] = ["err", round((time.time() - t) * 1e3, 2), str(e).splitlines()[0][:160]]
json.dump({"map": M, "cores": recs, "read_s": t1 - t0}, open(out + ".json", "w"))

# ---- summary: the groups with a RISC still looping
WN = ["it", "xq", "pq", "cr_sent", "m_q", "rows", "J", "nexp", "g_n", "g_r", "g_q", "g_st", "g_i", "o_s", "o_busy"]
WN += ["o_iss", "o_land"] + [f"o_k{s}" for s in range(8)] + ["dl_n", "dl_e", "dl_r", "dl_busy", "a_q", "hc_sent"]
WN += ["xc_sent", "rd_iss", "npw_iss", "npw_ack", "pw_iss", "at_ack"]
RN = ["it", "w_n", "w_dn", "freed", "b_s", "x_cred", "l_q", "l_cons", "pq", "h_q", "h_cons", "z_sent", "drained"]
RN += ["xq", "m_q", "a_q", "rows", "J", "d_n", "d_r", "y_state", "nexp"]
lines = [f"wsdump: {len(recs)} cores read in {t1 - t0:.1f} s"]
live = {}
for r in recs:
    if "dbg" not in r or "dbg2" not in r:
        lines.append(f"  unreadable {r['rc']} dev {r['dev']} g {r['g']} j {r['j']}: {r.get('err', r.get('err2'))}")
        continue
    bl, nl = r["dbg2"][0] != r["dbg"][0], r["dbg2"][128] != r["dbg"][128]
    r["live"] = (bl, nl)
    if bl or nl:
        live.setdefault((tuple(r["rc"]), r["dev"], r["g"]), []).append(r)
bad1 = [
    (r["dev"], r["g"], r["j"], r["noc1"][0], r["noc1"][1]) for r in recs if r["noc1"][0] != "ok" or r["noc1"][1] > 5
]
lines.append(f"NOC1 reads failed or > 5 ms: {len(bad1)} cores: {bad1[:60]}")
lines.append(f"groups with a RISC still looping: {sorted((k[0], k[1], k[2]) for k in live)}")
for key in sorted(live):
    rs = sorted(live[key], key=lambda r: r["j"])
    lines.append(f"== chip {key[0]} dev {key[1]} group {key[2]}: {len(rs)} live cores")
    for r in rs:
        b, n = r["dbg2"], r["dbg2"][128:]
        wb = " ".join(f"{k}={b[i]}" for i, k in enumerate(WN[:37]) if k not in ("it", "J", "rows", "nexp"))
        wr = " ".join(f"{k}={n[i]}" for i, k in enumerate(RN) if k not in ("it", "J", "rows", "nexp"))
        slots = " | ".join(
            f"s{s}: occ={n[24 + 8 * s]} e={n[25 + 8 * s]} base={n[26 + 8 * s]} warr={r['warr'][s]} "
            f"live/done={n[27 + 8 * s]} sent={n[28 + 8 * s]},{n[29 + 8 * s]} fwd/nk={n[30 + 8 * s]:#x} "
            f"cred={r['cred'][s]},{r['cred'][K + s]} freew={r['freew'][s]}"
            for s in range(K)
        )
        outst = [[r["niu"][q][0x10 + t] for t in range(16)] for q in (0, 1)]
        niu = f"niu0 rd_resp={r['niu'][0][0x2]} outst={outst[0]} | niu1 rd_resp={r['niu'][1][0x2]} outst={outst[1]}"
        lines.append(f"  j{r['j']:2d} {r['loc']} live(B,N)={r['live']} rows={n[16]}")
        lines.append(f"     BRISC: {wb}")
        lines.append(f"     NCRISC: {wr} | nc_rd_iss={n[96]} nc_npw={n[97]},{n[98]} nc_pw={n[99]} nc_at={n[100]}")
        lines.append(f"     slots: {slots}")
        lines.append(f"     scr={r['scr']} hcred={r['hcred'][0]} xcred={r['xcred']} lcred={r['lcred']}")
        lines.append(f"     {niu}")
        if r["j"] == 24 or r["j"] == 0:
            lines.append(f"     hub? hflags={r['hflags']} hcons={r['hcons']}")
        lines.append(f"     hcolf={r['hcolf']} xflags={r['xflags']} lflags={r['lflags']}")
txt = "\n".join(lines)
open(out + ".txt", "w").write(txt + "\n")
print(txt)
