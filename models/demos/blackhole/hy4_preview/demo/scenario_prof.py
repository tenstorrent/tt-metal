# hy4prof (2026-11-24): prefill cost / occupancy probes for the Hy4 engine, in-process (no vLLM). Scenarios: pfprof, occ.
import json
import os
import tempfile
import time

from models.demos.blackhole.hy4_preview.demo import scenario_chunked as SC
from models.demos.blackhole.hy4_preview.demo import scenarios as S

R = S.R


def _hyb(ctx, cap):
    if getattr(ctx, "hybrid_file", None) is None:
        ctx.hybrid_file = tempfile.NamedTemporaryFile("w", suffix=".hybrid", delete=False).name
    with open(ctx.hybrid_file, "w") as f:
        f.write(f"{cap}\n")
    os.environ["HY4_PF_HYBRID_FILE"] = ctx.hybrid_file


def pfprof(ctx, cases=None, seed=21):
    """DEMO_PFPROF='hyb:rows:len,...' (hyb = hybrid cap written to the live file: 0 = pool path, 12288 = chain for prompts <= cap).
    One cold prefill call per case (prefix cache off); prints DEMO_PFPROF json with wall seconds and ms/token (per computed token over all rows and per longest row).
    """
    eng = ctx.eng
    S.set_pfx(ctx, False)
    cases = cases or os.environ.get("DEMO_PFPROF", "0:1:16384,0:4:16384").split(",")
    for c in cases:
        hyb, rows, L = (int(x) for x in c.split(":"))
        _hyb(ctx, hyb)
        S.release_all(eng)
        pr = {r: S.prompt(seed + r, L) for r in range(rows)}
        f, _, dt, _ = S.prefill(ctx, pr)
        d = dict(
            hyb=hyb,
            rows=rows,
            len=L,
            wall=round(dt, 3),
            ms_per_tok_total=round(1e3 * dt / (L * rows), 3),
            ms_per_tok_row=round(1e3 * dt / L, 3),
        )
        print("DEMO_PFPROF " + json.dumps(d), flush=True)
        ctx.perf.append(dict(kind="pfprof", **d))
        S.release_all(eng)
    ctx.gate("pfprof", "done", True, str(len(cases)))


def occ(ctx, L=32768, arms=None, dec_len=2048, seed=31):
    """3 short decoders (rows 0-2) + one long cold prompt on row 3. arms 'mono' (one blocking prefill call) or 'n:m' (n chunks then m decode rounds: the interleave unit).
    Reports prefill wall, decode-active fraction of the window, decode tokens/s over the window and per-token prefill cost.
    """
    eng = ctx.eng
    S.set_pfx(ctx, False)
    SC._hybrid_off(ctx)
    arms = arms or os.environ.get("DEMO_OCC", "mono,4:8,1:8").split(",")
    short = {r: S.prompt(seed + r, dec_len) for r in range(3)}
    L3 = S.prompt(seed + 9, L)
    for a in arms:
        S.release_all(eng)
        f, _, _, _ = S.prefill(ctx, short)
        dec = {r: [f[r]] for r in range(3)}
        # decode alone reference for this arm (rate of the 3 decoders, no prefill)
        t = time.perf_counter()
        n0 = sum(SC._round(eng, dec, [0, 1, 2]) for _ in range(16))
        alone = n0 / (time.perf_counter() - t)
        if a == "mono":
            t = time.perf_counter()
            fm, _, dt, _ = S.prefill(ctx, {3: L3})
            wall = time.perf_counter() - t
            d = dict(
                arm=a,
                L=L,
                wall=round(wall, 2),
                prefill_s=round(dt, 2),
                chunk_wall=round(dt, 2),
                round_wall=0.0,
                rounds=0,
                dec_tokens=0,
                active_frac=0.0,
                dec_tok_s_window=0.0,
            )
        else:
            n, m = (int(x) for x in a.split(":"))
            h = eng.prefill_begin({3: L3})
            r = SC._drive(ctx, [h], n, m, dec, [0, 1, 2])
            eng.prefill_end(h)
            d = dict(
                arm=a,
                L=L,
                wall=round(r["wall"], 2),
                chunk_wall=round(r["chunk_wall"], 2),
                round_wall=round(r["round_wall"], 2),
                rounds=r["rounds"],
                dec_tokens=r["dec_tokens"],
                active_frac=round(r["round_wall"] / r["wall"], 3),
                dec_tok_s_window=round(r["dec_tokens"] / r["wall"], 2),
            )
        d["prefill_ms_per_tok"] = round(1e3 * d["chunk_wall"] / L, 3)
        d["dec_alone_tok_s"] = round(alone, 2)
        print("DEMO_OCC " + json.dumps(d), flush=True)
        ctx.perf.append(dict(kind="occ", **d))
    S.release_all(eng)
    ctx.gate("occ", "done", True, str(arms))


SCENARIOS = {"pfprof": pfprof, "occ": occ}


# ------------------------------------------------------------------------------------------------ per-layer timing + device profiler (layer subset; outputs are NOT meaningful, timing only)
import glob
import shutil
import statistics


def _wrap_layers(ctx, state):
    """wrap prefill_chunk of every chain layer: records per-layer host-dispatch seconds and device-synced seconds (state['rec'] list of (L, host, synced)); optional profiler flush per layer."""
    import ttnn

    eng = ctx.eng
    md = eng.ch.md
    for ly in eng.ch.layers:
        if getattr(ly, "_prof_wrapped", False):
            continue
        orig = ly.prefill_chunk

        def mk(ly, orig):
            def w(x4, start, ids_by_layer, *a, **k):
                if not state.get("on"):
                    return orig(x4, start, ids_by_layer, *a, **k)
                prof = state.get("prof") and start == state.get("prof_start")
                if prof and not state.get("pre_done"):
                    ttnn.synchronize_device(md)
                    state["dump"]("pre")
                    state["pre_done"] = True
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                y = orig(x4, start, ids_by_layer, *a, **k)
                t1 = time.perf_counter()
                ttnn.synchronize_device(md)
                t2 = time.perf_counter()
                state["rec"].append((ly.L, start, t1 - t0, t2 - t0))
                if prof:
                    state["dump"](f"L{ly.L}")
                return y

            return w

        ly.prefill_chunk = mk(ly, orig)
        ly._prof_wrapped = True


def pflayer(ctx, rows_list=None, L=2048, ks=None, seed=41):
    """Per-layer timing of the first K chain layers (HY4_SERVE_LAYERS subset boot). DEMO_PFLAYER='rows,...' DEMO_PFL_L=tokens DEMO_PFL_KS='1,2,3,4'.
    pass A: chunk wall (no per-layer syncs) for layer prefixes ks (eng.ch.layers[:k]); pass B: per-layer host / synced seconds for the whole subset (syncs between layers).
    """
    eng = ctx.eng
    ch = eng.ch
    S.set_pfx(ctx, False)
    SC._hybrid_off(ctx)
    rows_list = rows_list or [int(x) for x in os.environ.get("DEMO_PFLAYER", "1,4").split(",")]
    L = int(os.environ.get("DEMO_PFL_L", L))
    ks = ks or [int(x) for x in os.environ.get("DEMO_PFL_KS", "1,2,3,4").split(",")]
    full = list(ch.layers)
    chunks = []
    pp = eng.pp
    orig_pf = pp.prefill

    def wrapped(*a, **k):
        res = orig_pf(*a, **k)
        chunks.append(list(res.chunk_sec))
        return res

    pp.prefill = wrapped
    state = {"on": False, "rec": []}
    _wrap_layers(ctx, state)
    try:
        for rows in rows_list:
            pr = {r: S.prompt(seed + r, L) for r in range(rows)}
            for k in ks:
                ch.layers = full[:k]
                S.release_all(eng)
                chunks.clear()
                S.prefill(ctx, pr)
                S.release_all(eng)
                cs = chunks[-1][1:] if len(chunks[-1]) > 1 else chunks[-1]
                d = dict(
                    rows=rows,
                    nlayers=k,
                    L=L,
                    chunks=len(chunks[-1]),
                    chunk_med_s=round(statistics.median(cs), 4),
                    chunk_all=[round(x, 4) for x in chunks[-1]],
                )
                print("DEMO_PFLAYER_A " + json.dumps(d), flush=True)
            ch.layers = full
            S.release_all(eng)
            state["rec"].clear()
            state["on"] = True
            S.prefill(ctx, pr)
            state["on"] = False
            S.release_all(eng)
            by = {}
            for lid, start, host, syn in state["rec"]:
                if start > 0:
                    by.setdefault(lid, []).append((host, syn))
            for lid, v in sorted(by.items()):
                print(
                    "DEMO_PFLAYER_B "
                    + json.dumps(
                        dict(
                            rows=rows,
                            layer=lid,
                            host_ms=round(1e3 * statistics.median(x[0] for x in v), 2),
                            synced_ms=round(1e3 * statistics.median(x[1] for x in v), 2),
                            n=len(v),
                        )
                    ),
                    flush=True,
                )
    finally:
        ch.layers = full
        pp.prefill = orig_pf
    ctx.gate("pflayer", "done", True, str(rows_list))


def pftracy(ctx, rows_list=None, seed=51):
    """device profiler of ONE steady-state 512-row chunk (chunk 1 of a 1024-token call) per layer: flushes + copies cpp_device_perf_report.csv after every layer to OUT/prof_r<rows>_<seg>.csv (needs TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1)."""
    import ttnn

    eng = ctx.eng
    md = eng.ch.md
    S.set_pfx(ctx, False)
    SC._hybrid_off(ctx)
    rows_list = rows_list or [int(x) for x in os.environ.get("DEMO_PFLAYER", "1,4").split(",")]
    out = os.environ.get("DEMO_PROF_OUT", "/out17/hy4prof_prof")
    os.makedirs(out, exist_ok=True)
    state = {"on": False, "rec": [], "prof": True, "prof_start": 512}
    cur = {"rows": 0}

    def dump(seg):
        ttnn.ReadDeviceProfiler(md)
        fs = glob.glob(
            "/home/container_app_user/tt-metal/generated/profiler/.logs/cpp_device_perf_report.csv"
        ) + glob.glob(
            "/home/container_app_user/tt-metal/generated/profiler/**/cpp_device_perf_report.csv", recursive=True
        )  # (** skips the hidden .logs dir: the explicit .logs path is the hy4prof profiler path fix)
        if not fs:
            print("DEMO_PROF no csv found after", seg, flush=True)
            return
        f = max(fs, key=os.path.getmtime)
        shutil.copy(f, os.path.join(out, f"prof_r{cur['rows']}_{seg}.csv"))
        print("DEMO_PROF saved", seg, os.path.getsize(f), flush=True)

    state["dump"] = dump
    _wrap_layers(ctx, state)
    for rows in rows_list:
        cur["rows"] = rows
        pr = {r: S.prompt(seed + r, 1024) for r in range(rows)}
        S.release_all(eng)
        S.prefill(ctx, pr)  # warm (eager kernels compiled, caches)
        S.release_all(eng)
        state["on"] = True
        state["pre_done"] = False
        ttnn.ReadDeviceProfiler(md)
        S.prefill(ctx, pr)
        ttnn.synchronize_device(md)
        dump("tail")
        state["on"] = False
        S.release_all(eng)
        for lid, start, host, syn in state["rec"]:
            if start == 512:
                print(
                    "DEMO_PFLAYER_B "
                    + json.dumps(
                        dict(
                            rows=rows, layer=lid, host_ms=round(1e3 * host, 2), synced_ms=round(1e3 * syn, 2), prof=True
                        )
                    ),
                    flush=True,
                )
        state["rec"].clear()
    ctx.gate("pftracy", "done", True, str(rows_list))


SCENARIOS.update({"pflayer": pflayer, "pftracy": pftracy})


def lgsweep(ctx, L=None, seed=71):
    """one cold prefill of an L-token prompt (row 0, pool path) per flag configuration IN THE SAME BOOT (flags are read per call): logits of the last prompt token compared with the first (no-flag) run.
    DEMO_LGL=<tokens> (default 16384), DEMO_LGCFG = ';'-separated configs 'name:FLAG=1,FLAG=1' (default: every hy4opt flag alone and all).
    """

    L = L or int(os.environ.get("DEMO_LGL", "16384"))
    cfgs = os.environ.get("DEMO_LGCFG")
    if cfgs:
        cfgs = [c.split(":", 1) for c in cfgs.split(";")]
    else:
        allf = [
            "HY4_OPT_MERGE",
            "HY4_OPT_TILESCALE",
            "HY4_OPT_RS",
            "HY4_PF_SKIPHEAD",
            "TP32PF_PADSPREAD",
            "TP32PF_SPLITMT",
            "TP32PF_K2_SPREAD",
        ]
        cfgs = [["ctl", ""], ["ctl2", ""]] + [[f.lower(), f"{f}={'8' if f.endswith('SPLITMT') else '1'}"] for f in allf]
        cfgs.append(["all", ",".join(f"{f}={'8' if f.endswith('SPLITMT') else '1'}" for f in allf)])
    eng = ctx.eng
    S.set_pfx(ctx, False)
    pr = {0: S.prompt(seed, L)}
    keys = [
        "HY4_OPT_MERGE",
        "HY4_OPT_TILESCALE",
        "HY4_OPT_RS",
        "HY4_PF_SKIPHEAD",
        "TP32PF_PADSPREAD",
        "TP32PF_SPLITMT",
        "TP32PF_K2_SPREAD",
    ]
    base = None
    for name, flags in cfgs:
        for k in keys:
            os.environ.pop(k, None)
        for kv in [x for x in flags.split(",") if x]:
            k, v = kv.split("=")
            os.environ[k] = v
        S.release_all(eng)
        first, md5, dt, _ = S.prefill(ctx, pr)
        lg = ctx.eng.pp  # logits come from the tapped md5 list; fetch via the engine result stored by the demo tap
        res = getattr(ctx, "last_logits", None)
        d = dict(cfg=name, flags=flags, first=int(first[0]), md5=md5.get(0), sec=round(dt, 2))
        print("DEMO_LGSWEEP " + json.dumps(d), flush=True)
    for k in keys:
        os.environ.pop(k, None)
    S.release_all(eng)
    ctx.gate("lgsweep", "done", True, str(len(cfgs)))


SCENARIOS.update({"lgsweep": lgsweep})


def rows4(ctx, L=None, reps=None, seed=81):
    """hang probe (hy4opt e2e perf scenario hung in the 4-row x 4096 prefill with the flags on): cold prefill of 4 rows x L tokens, DEMO_R4_CFG configs ('name:FLAG=v,...;...'), each DEMO_R4_REPS times; prints a line before / after every call."""
    import time as _t

    L = L or int(os.environ.get("DEMO_R4_L", "4096"))
    reps = reps or int(os.environ.get("DEMO_R4_REPS", "3"))
    keys = [
        "HY4_OPT_MERGE",
        "HY4_OPT_TILESCALE",
        "HY4_OPT_RS",
        "HY4_PF_SKIPHEAD",
        "TP32PF_PADSPREAD",
        "TP32PF_SPLITMT",
        "TP32PF_K2_SPREAD",
    ]
    cfgs = [c.split(":", 1) for c in os.environ.get("DEMO_R4_CFG", "ctl:").split(";")]
    eng = ctx.eng
    S.set_pfx(ctx, False)
    for name, flags in cfgs:
        for k in keys:
            os.environ.pop(k, None)
        for kv in [x for x in flags.split(",") if x]:
            k, v = kv.split("=")
            os.environ[k] = v
        for i in range(reps):
            pr = {r: S.prompt(seed + 10 * i + r, L) for r in range(4)}
            S.release_all(eng)
            print(f"DEMO_R4 start {name} rep {i}", flush=True)
            t = _t.time()
            first, md5, dt, _ = S.prefill(ctx, pr)
            print(f"DEMO_R4 done {name} rep {i} {dt:.1f}s", flush=True)
    for k in keys:
        os.environ.pop(k, None)
    S.release_all(eng)
    ctx.gate("rows4", "done", True, str(len(cfgs)))


SCENARIOS.update({"rows4": rows4})


def ladder(ctx, rounds=32):
    """hang bisect (hy4opt e2e perf scenario hung twice with the flags on, in a prefill that follows decode rounds): per flag configuration the perf ladder (1-row prefill, release, 4-row prefill, decode rounds) at DEMO_LAD_L (default 8192,16384), flags toggled per call in ONE (warm) boot.
    DEMO_LAD_CFG 'name:FLAG=v,...;...'."""
    keys = [
        "HY4_OPT_MERGE",
        "HY4_OPT_TILESCALE",
        "HY4_OPT_RS",
        "HY4_PF_SKIPHEAD",
        "TP32PF_PADSPREAD",
        "TP32PF_SPLITMT",
        "TP32PF_K2_SPREAD",
    ]
    sizes = [int(x) for x in os.environ.get("DEMO_LAD_L", "8192,16384").split(",")]
    cfgs = [c.split(":", 1) for c in os.environ.get("DEMO_LAD_CFG", "ctl:").split(";")]
    eng = ctx.eng
    S.set_pfx(ctx, False)
    for name, flags in cfgs:
        for k in keys:
            os.environ.pop(k, None)
        for kv in [x for x in flags.split(",") if x]:
            k, v = kv.split("=")
            os.environ[k] = v
        for L in sizes:
            S.release_all(eng)
            print(f"DEMO_LAD start {name} L={L} 1row", flush=True)
            f, _, dt, _ = S.prefill(ctx, {0: S.prompt(11, L)})
            eng.release(0)
            print(f"DEMO_LAD done {name} L={L} 1row {dt:.1f}s; start 4rows", flush=True)
            f, _, dt4, _ = S.prefill(ctx, {r: S.prompt(12 + r, L) for r in range(4)})
            print(f"DEMO_LAD done {name} L={L} 4rows {dt4:.1f}s; start decode", flush=True)
            st, ms, acc = S.decode(ctx, f, rounds)
            print(f"DEMO_LAD done {name} L={L} decode {sum(ms)/len(ms):.1f} ms/round", flush=True)
    for k in keys:
        os.environ.pop(k, None)
    S.release_all(eng)
    ctx.gate("ladder", "done", True, str(len(cfgs)))


SCENARIOS.update({"ladder": ladder})
