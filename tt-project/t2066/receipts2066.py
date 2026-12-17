#!/usr/bin/env python3
"""Task 2066: read-only receipts of task 2062's ErosMax rows (files only, no device)."""
import json, os, re, hashlib, statistics as st, subprocess, datetime, sys
OUT = "/home/smarton/fasth3/data/t2062/out"
PAIRS = "/home/smarton/fasth3/private/t2062/pairs"
RAWSUM = PAIRS + "/SHA256-raw-clips.txt"
ARMS = ["fast31a", "e41", "e51", "e31cs"]
LOGS = {"j2": "run-j2-1-h-1217-034258.log", "j3": "run-j3-1-h-1217-034857.log"}
JOBS = {"j1": "376", "j2": "380", "j3": "381"}
PST = datetime.timedelta(hours=-8)

def sha(p):
    return subprocess.run(["sha256sum", p], capture_output=True, text=True, check=True).stdout.split()[0]

def ts(s):  # log time "2026-12-17 11:45:34.287" (UTC) -> epoch float
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()

def pst(e):
    return datetime.datetime.fromtimestamp(e, datetime.timezone.utc).astimezone(datetime.timezone(PST)).strftime("%H:%M:%S.%f")[:-3] + " PST"

# ---- part 1: manifest
rawsums = {}
for l in open(RAWSUM):
    h, n = l.split()
    rawsums[n] = h
raw_report, raw_cache = {}, {}
def raw(arm_or_srv, seed):
    # j1 raw clip
    name = f"clip-{arm_or_srv}-s{seed}.mp4"
    if name not in raw_cache:
        p = f"{OUT}/j1/{name}"
        h = sha(p)
        raw_cache[name] = {"path": p, "sha256": h, "listed_in_SHA256-raw-clips.txt": rawsums.get(name),
                           "match": rawsums.get(name) == h, "bytes": os.path.getsize(p), "broker_job": JOBS["j1"],
                           "job_run": "j1 (job 376, 03:28:56-03:33:59 PST, single clips with sound)",
                           "source": f"{OUT}/j1/clips.jsonl"}
    return raw_cache[name]
files = []
pairs = []
for arm in ARMS:
    d = f"{PAIRS}/t2062-{arm}"
    for root, dirs, fs in os.walk(d):
        dirs[:] = [x for x in dirs if x != ".work"]
        for f in sorted(fs):
            p = os.path.join(root, f)
            m = re.search(r"-s(\d\d)", f)
            seed = int(m.group(1)) if m else None
            files.append({"name": f, "path": p, "bytes": os.path.getsize(p), "sha256": sha(p), "seed": seed,
                          "kind": "pair video" if f.endswith(".mp4") else "still",
                          "left": "srv (8 small + 3 full, LCM)", "right": arm,
                          "pair": f"{arm}-s{seed}"})
    for s in (42, 43, 44):
        pairs.append({"pair": f"{arm}-s{s}", "seed": s, "left_recipe": "srv (8+3 LCM, as served on the web)", "right_recipe": arm,
                      "left_raw": raw("srv", s), "right_raw": raw(arm, s),
                      "tsv": f"{d}/.work/pairs-srv-{arm}.tsv"})
raw_mismatch = [k for k, v in raw_cache.items() if not v["match"]]

# ---- part 2/3: batches
def load_rows(j):
    return [json.loads(l) for l in open(f"{OUT}/{j}/rows.jsonl")]
def parse_log(j):
    ev = []
    for i, l in enumerate(open(f"{OUT}/{j}/{LOGS[j]}", errors="replace"), 1):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \| ", l)
        if not m: continue
        t = ts(m.group(1)); kind = None
        if " - fl2va 1344x768" in l: kind = "start"
        elif "program cache misses:" in l: kind = "end"
        elif "Saved:" in l and ".part.mp4" in l: kind = "saved"
        elif "VAE decode profile:" in l: kind = "vae"
        elif 'ROW {"at"' in l:
            kind = "row"
        if kind: ev.append((i, t, kind, l))
    return ev
batches = []
for j in ("j2", "j3"):
    rows = load_rows(j); ev = parse_log(j)
    load = [r for r in rows if r["row"] == "load"][0]
    for b in [r for r in rows if r["row"] == "batch"]:
        arm = b["arm"]
        timed = [r for r in rows if r["row"] == "clip" and r["arm"] == arm and r.get("kind") == "timed"]
        timed.sort(key=lambda r: r["seed"])
        assert len(timed) == b["requests"] == 10
        # the timed block's rows are appended after the batch ran: find the burst of 10 clip rows in the log
        burst = [e for e in ev if e[2] == "row" and f'"cell": "{arm}"' in e[3] and '"row": "clip"' in e[3] and '"kind": "timed"' in e[3]]
        first_burst = burst[0][0]
        starts = [e for e in ev if e[2] == "start" and e[0] < first_burst][-10:]
        ends = [e for e in ev if e[2] == "end" and e[0] < first_burst][-10:]
        vaes = [e for e in ev if e[2] == "vae" and e[0] < first_burst][-10:]
        saved = [e for e in ev if e[2] == "saved" and e[0] < burst[-1][0] and e[0] > starts[0][0]]
        saved = saved[:10]
        assert len(starts) == len(ends) == len(vaes) == 10 and len(saved) == 10, (j, arm, len(starts), len(ends), len(saved))
        dev = [r["dev_end_s"] for r in timed]; wall = [r["wall_s"] for r in timed]
        ready = [r["ready_s"] for r in timed]; exp = [r["export_s"] for r in timed]
        # anchor t0: last saved-file log time minus last ready_s; cross-check against others
        t0_est = [saved[k][1] - ready[k] for k in range(10)]
        t0 = st.median(t0_est)
        # pipeline log start/end per request, seconds since estimated t0
        ps = [starts[k][1] - t0 for k in range(10)]; pe = [ends[k][1] - t0 for k in range(10)]
        # driver-based gap: time between requests that is not inside the pipeline() call
        drv_gap = [round(dev[0] - wall[0], 3)] + [round(dev[k] - dev[k-1] - wall[k], 3) for k in range(1, 10)]
        # log-based gap: pipeline log end of k-1 to log start of k
        log_gap = [round(starts[k][1] - ends[k-1][1], 3) for k in range(1, 10)]
        def stats(v): return {"min": round(min(v), 3), "median": round(st.median(v), 3), "max": round(max(v), 3), "n": len(v)}
        reqs = []
        for k, r in enumerate(timed):
            reqs.append({"seed": r["seed"], "wall_s": wall[k], "dev_end_s": dev[k], "export_s": exp[k], "ready_s": ready[k],
                         "driver_gap_before_s": drv_gap[k],
                         "pipeline_log_start_s_since_t0": round(ps[k], 3), "pipeline_log_end_s_since_t0": round(pe[k], 3),
                         "pipeline_log_start_utc": starts[k][1], "pipeline_log_end_utc": ends[k][1],
                         "vae_profile_line_utc": vaes[k][1], "saved_line_utc": saved[k][1],
                         "log_lines": {"start": starts[k][0], "end": ends[k][0], "vae": vaes[k][0], "saved": saved[k][0]},
                         "rows_row_n": r["n"], "sha": r["sha"], "audio_sha": r["audio_sha"]})
        batches.append({
            "job_run": j, "broker_job": JOBS[j], "arm": arm, "requests": 10, "seeds": [r["seed"] for r in timed],
            "forwards": [r for r in rows if r["row"] == "cell" and r["cell"] == arm][0]["forwards"],
            "t0_estimate_utc": round(t0, 3), "t0_estimate_pst": pst(t0),
            "t0_spread_s": round(max(t0_est) - min(t0_est), 3),
            "first_submit": "t0 of the driver: all 10 requests are one queue worked back to back by one worker; t0 is not logged, estimated from each Saved-line time minus its ready_s (median, spread given)",
            "first_pipeline_log_start_pst": pst(starts[0][1]),
            "last_pipeline_log_end_pst": pst(ends[-1][1]),
            "last_saved_file_pst": pst(saved[-1][1]),
            "dev_end_last_s": dev[-1], "ready_last_s": ready[-1],
            "device_complete_per_clip_s": round(dev[-1] / 10, 3), "video_ready_per_clip_s": round(ready[-1] / 10, 3),
            "batch_row": {k: b[k] for k in ("dev_s", "ready_s", "dev_per_clip_s", "ready_per_clip_s", "wall_sum_s", "load1", "aiclk")},
            "shared_job_and_load": f"yes: one job ({JOBS[j]}), one process (pid {timed[0]['pid']}), one model load row (load_s {load['load_s']}); blocks run one after another in it",
            "load1_at_batch_row": b["load1"], "load1_per_clip_rows": [r["load1"] for r in timed],
            "aiclk_batch": b["aiclk"], "aiclk_load_row": load["aiclk"],
            "gap_driver_s": stats(drv_gap), "gap_driver_first_request_is_pre_call_to_dev_end": drv_gap[0],
            "gap_pipeline_log_s": stats(log_gap),
            "gap_note": "per-request device start/end are not logged. Gap here = (a) driver: dev_end[k]-dev_end[k-1]-wall_s[k] (all host work between two pipeline() calls plus the host work after the call, incl. np.asarray(video), audio .cpu(), row building); (b) log: 'fl2va' line of request k minus 'program cache misses' line of request k-1 (first and last log line of a pipeline call)",
            "export": "host thread (ThreadPoolExecutor(1)) hashes and exports request k while the worker already runs request k+1: it does not hold the device; it competes for host CPU/GIL; export_s %s" % stats(exp),
            "export_s": stats(exp),
            "per_request": reqs,
            "sources": {"rows": f"{OUT}/{j}/rows.jsonl", "log": f"{OUT}/{j}/{LOGS[j]}", "driver": "/home/smarton/fasth3/tt-metal/tt-project/t2062/b10_2062.py"},
        })
        # log-vs-driver cross-check: pipeline log end vs t0+dev_end
        batches[-1]["crosscheck_log_end_minus_dev_end_s"] = stats([round(pe[k] - dev[k], 3) for k in range(10)])
json.dump({"files": files, "pairs": pairs, "raw_mismatch": raw_mismatch, "batches": batches}, open("/home/smarton/fasth3/tt-metal/tt-project/t2066/partials.json", "w"), indent=1)
print("files", len(files), "pairs", len(pairs), "raw mismatch", raw_mismatch)
for b in batches:
    print(b["job_run"], b["arm"], b["device_complete_per_clip_s"], b["video_ready_per_clip_s"], "t0", b["t0_estimate_pst"], "spread", b["t0_spread_s"],
          "gapdrv", b["gap_driver_s"], "gaplog", b["gap_pipeline_log_s"], "xcheck", b["crosscheck_log_end_minus_dev_end_s"], "load", b["load1_at_batch_row"])
