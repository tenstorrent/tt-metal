#!/usr/bin/env python3
"""Task 2066: assemble RECEIPTS-ltx-rt-mac.json from partials.json (receipts2066.py) and the saved rows."""
import json, statistics as st, hashlib, subprocess
OUT = "/home/smarton/fasth3/data/t2062/out"
P = json.load(open("/home/smarton/fasth3/tt-metal/tt-project/t2066/partials.json"))
def rows(j):
    return [(i, json.loads(l)) for i, l in enumerate(open(f"{OUT}/{j}/rows.jsonl"), 1)]
med = lambda v: round(st.median(v), 3)
# rows-file line number per request
for b in P["batches"]:
    rs = {r["seed"]: (i, r) for i, r in rows(b["job_run"]) if r["row"] == "clip" and r["arm"] == b["arm"] and r.get("kind") == "timed"}
    for q in b["per_request"]:
        q["rows_file_line"] = rs[q["seed"]][0]
# ---- reconcile single clips (j1) and batch rows
def parts(r):
    sec = r["sections_s"]; se = r["step_end_s"]; ns = r["stage_steps"][0]
    first = se[0]
    steady_small = [round(se[i] - se[i-1], 3) for i in range(1, ns)]
    stageA = se[ns-1]
    up = r["upscale_s"]
    stageB = round(se[-1] - se[ns-1] - up, 3)  # full steps incl. its set-up
    tail = round(sec["denoising"] - se[-1], 3)
    summ = sec["encoder"] + sec["vae_encode"] + sec["denoising"] + sec["audio"] + sec["vae"]
    return {"wall_s": r["wall_s"], "encoder": sec["encoder"], "vae_encode": sec["vae_encode"],
            "small_first_step_incl_preamble": first, "small_steady_each": steady_small,
            "small_stage_total": stageA, "upscale": up, "full_stage_total_incl_setup": stageB,
            "denoise_tail_after_last_step": tail, "denoising_section": sec["denoising"], "audio": sec["audio"],
            "vae": sec["vae"], "sections_sum": round(summ, 3), "residue_wall_minus_sections": round(r["wall_s"] - summ, 3),
            "residue_stage_check": round(sec["denoising"] - (stageA + up + stageB + tail), 3)}
def agg(plist):
    out = {}
    for k in plist[0]:
        if k == "small_steady_each":
            out[k] = [med([p[k][i] for p in plist]) for i in range(len(plist[0][k]))]
        else:
            out[k] = med([p[k] for p in plist])
    return out
recon = {}
j1 = [(i, r) for i, r in rows("j1") if r["row"] == "clip" and r.get("kind") == "timed"]
for arm in ("srv", "fast31a", "e41", "e51", "e31cs"):
    rs = [(i, r) for i, r in j1 if r["arm"] == arm]
    recon["single_" + arm] = {"seeds": [r["seed"] for i, r in rs], "rows_file": f"{OUT}/j1/rows.jsonl", "lines": [i for i, r in rs],
                              "median": agg([parts(r) for i, r in rs]),
                              "load1": [r["load1"] for i, r in rs], "aiclk": [r["aiclk"] for i, r in rs]}
for b in P["batches"]:
    rs = [r for i, r in rows(b["job_run"]) if r["row"] == "clip" and r["arm"] == b["arm"] and r.get("kind") == "timed"]
    recon[f"batch_{b['job_run']}_{b['arm']}"] = {"median_of_10": agg([parts(r) for r in rs]), "rows_file": b["sources"]["rows"]}
    wall = [q["wall_s"] for q in b["per_request"]]; gap = [q["driver_gap_before_s"] for q in b["per_request"]]
    b["identity_dev_end_last"] = {"sum_wall_s": round(sum(wall), 3), "sum_driver_gaps_s": round(sum(gap), 3),
        "sum": round(sum(wall) + sum(gap), 3), "dev_end_last_s": b["dev_end_last_s"],
        "note": "identity by definition of the driver gap (dev_end[k]-dev_end[k-1]-wall[k]); it is not an independent check. The independent check is the log: pipeline log end of the last request vs t0+dev_end (crosscheck_log_end_minus_dev_end_s)"}
    b["per_clip_split_s"] = {"wall_median": med(wall), "driver_gaps_total_over_10": round(sum(gap) / 10, 3),
        "device_complete_per_clip": b["device_complete_per_clip_s"],
        "last_export_tail_over_10 (ready_last - dev_end_last)/10": round((b["ready_last_s"] - b["dev_end_last_s"]) / 10, 3),
        "video_ready_per_clip": b["video_ready_per_clip_s"]}
single_key = {"fast31x10": "fast31a", "e41x10": "e41", "e51x10": "e51", "e31csx10": "e31cs"}
gap8 = []
for b in P["batches"]:
    s = recon["single_" + single_key[b["arm"]]]["median"]
    gap8.append({"recipe": b["arm"], "job_run": b["job_run"], "single_clip_wall_median_s": s["wall_s"],
        "single_minus_8.0": round(s["wall_s"] - 8.0, 3),
        "device_complete_per_clip_s": b["device_complete_per_clip_s"], "dc_minus_8.0": round(b["device_complete_per_clip_s"] - 8.0, 3),
        "video_ready_per_clip_s": b["video_ready_per_clip_s"], "ready_minus_8.0": round(b["video_ready_per_clip_s"] - 8.0, 3),
        "batch_minus_single_wall_s": round(b["device_complete_per_clip_s"] - s["wall_s"], 3),
        "of_which_between_call_host_gaps_s": b["per_clip_split_s"]["driver_gaps_total_over_10"],
        "of_which_wall_difference_s": round(b["per_clip_split_s"]["wall_median"] - s["wall_s"], 3)})
gap8.insert(0, {"recipe": "srv (8+3 served)", "single_clip_wall_median_s": recon["single_srv"]["median"]["wall_s"],
    "single_minus_8.0": round(recon["single_srv"]["median"]["wall_s"] - 8.0, 3), "batch": "not rendered 10 at once in task 2062 (task 2055: 14.03 s a clip per run 8375 summary)"})
doc = {
 "task": "FastH3 #2066 (records only; no render, no device job, no timing run)",
 "made": "2026-12-17 PST, from saved files of task 2062 (run 8375)",
 "answers": "ltx-rt-mac note 2641c34250804101",
 "no_verdict": "no recipe is called passed, failed, closed or promoted here; Console: not measured",
 "times": "log times are UTC in the files; this file gives PST (UTC-8)",
 "definitions": {
   "device_complete_per_clip_s": "dev_end_s of request 10 / 10. dev_end_s = driver perf_counter after the pipeline() call returned AND after post-call host work (np.asarray(video), audio .cpu(), row building with two _host() calls, d._enter); NOT a device-side timestamp",
   "video_ready_per_clip_s": "ready_s of request 10 / 10; ready_s = seconds since t0 when the host export thread finished the MP4 (video + sound) of that request, file timed and then deleted",
   "t0": "perf_counter taken right after the quiet-gate 'mark start' and after one untimed warm clip; all 10 requests are one queue worked back to back by one worker (no server, no admission event, no simultaneous submit)",
   "device_start_end_per_request": "NOT logged. The log holds, per request, the first pipeline line ('fl2va ...') and the last ('program cache misses'), plus the VAE profile line and the exported file's Saved line; those are given as logged times. The driver's per-request clip rows are written to the log only after the batch ends (all 10 within 0.5 s), so they carry no request timing"},
 "part1_manifest": {"pair_files": P["files"], "pairs": P["pairs"],
   "raw_sha256_mismatch_vs_SHA256-raw-clips.txt": P["raw_mismatch"],
   "counts": {"files": len(P["files"]), "pair_videos": sum(1 for f in P["files"] if f["kind"] == "pair video"), "pairs": len(P["pairs"])},
   "notes": ["left side of every pair is srv (8 small + 3 full LCM as served), right side is the named recipe; both raw clips are from job 376 (j1)",
             "e31cs raw clips are byte-identical to fast31a raw clips (same sha256 in SHA256-raw-clips.txt)",
             "stills are frames 8, 24, 120 and the last frame of the pair video, plus 2x crops; bg/ has the mask and swim jpgs; .work/ (logs, tsv, first/last pictures) is not listed",
             "pair tsv per folder: <folder>/.work/pairs-srv-<arm>.tsv"]},
 "part2_batches": P["batches"],
 "part4_reconcile": recon, "part4_gap_to_8.0_s": gap8,
 "part4_open_cuts": {"records": "task 2062's rows hold no ranked cut list; measured only: one more small forward costs about 0.62-0.69 s a clip (run 8375 metrics), full forward first about 2.4 s (same). No estimate added here.",
                     "source": "/home/smarton/fasth3/tt-metal/tt-project/state/runs/8375/result.json (metrics)"},
 "not_held": ["per-request device start and device end (only the driver's post-call time and the pipeline's first/last log lines)",
              "any Console measurement", "VBench and spoken-word reads (task 2063 scores the same clips)",
              "a clean-host row: host load1 33-61 on every row (single-clip 45-61, 10 at once 33-45)",
              "the 8 + 3 recipe 10 at once (not rendered in task 2062)",
              "what the 0.23-0.27 s between-call host gap is made of (the records only show it is 0.015 s before request 1, when no export runs, and 0.23-0.27 s after, while the previous export runs on a host thread)"],
}
path = "/home/smarton/fasth3/private/t2062/pairs/RECEIPTS-ltx-rt-mac.json"
json.dump(doc, open(path, "w"), indent=1)
print(hashlib.sha256(open(path, "rb").read()).hexdigest(), path)
print(json.dumps(gap8, indent=0)[:2500])
print(json.dumps({k: recon[k]["median"] for k in ("single_srv", "single_fast31a")}, indent=0)[:1800])
