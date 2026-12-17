#!/usr/bin/env python3
"""Task 2058: the 10 at once rows. One line per arm of a batch job: (first submit to last end) / N beside the single-clip
row of the same arm, the gap named by stage.   b10rows2058.py <bh|bf> <bt|be|br|bw> [--json]
Task 2064: br / bw = the voice scene's picture references / first + last with a voice (arm bf; single clips: ovd, ovc)."""
import json
import statistics
import sys
from pathlib import Path

Q = Path("/home/smarton/fasth3/data/t2058/out")
SINGLE = {("bh", "served"): "ohd", ("bh", "hissol"): "ohc", ("bf", "served"): "ofd", ("bf", "hissol"): "ofc"}
NAME = {"served": "as served (dense)", "hissol": "with the proxy's Sol settings"}
MODEL = {"bh": "HyperFlow 8 forwards", "bf": "Flash 6 forwards"}
STAGES = (("text", "encoder"), ("picture encode", "vae_encode"), ("denoise", "denoising"), ("decode", "vae"), ("audio", "audio"))
m = statistics.mean


def split(rows):
    out = {label: m([sum(r["sections"].get(key, [0])) for r in rows]) for label, key in STAGES}
    out["rest of the call"] = m([r["call_s"] for r in rows]) - sum(out.values())
    return out


def main():
    arm, phase = sys.argv[1], sys.argv[2]
    kind = {"bt": "t", "be": "e", "br": "r", "bw": "v"}[phase]
    if kind in "rv":
        SINGLE.update({("bf", "served"): "ovd", ("bf", "hissol"): "ovc"})
    rows = [json.loads(l) for l in (Q / arm / "batch.jsonl").read_text().splitlines()]
    batches = [r for r in rows if r["row"] == "batch" and r["tag"].endswith(f"-{kind}")]
    if not batches:
        return
    job = batches[-1]["job"]
    res = []
    for b in [b for b in batches if b["job"] == job]:
        clips = [r for r in rows if r["row"] == "clip" and r["job"] == job and r["arm"] == b["arm"] and r["tag"] == b["tag"]]
        ready = [r for r in rows if r["row"] == "ready" and r["job"] == job and r["arm"] == b["arm"] and r["tag"] == b["tag"]]
        s_arm = SINGLE[(arm, b["arm"])]
        single = [json.loads(l) for l in (Q / s_arm / "results.jsonl").read_text().splitlines()]
        single = [r for r in single if r["timed"] and r["frames"] == b["frames"] and r["kind"] == b["kind"]]
        seen = {}
        for r in single:  # the last row of each seed
            seen[r["seed"]] = r
        single = list(seen.values())
        one, ten = split(single), split(clips)
        one_call = m([r["call_s"] for r in single])
        gap = {k: ten[k] - one[k] for k in one}
        gap["between calls"] = b["between_calls_s"]
        same = sum(1 for r in ready if r["seed"] in seen and seen[r["seed"]].get("frames_sha256") == r["frames_sha256"])
        fwd = [g for r in clips for g in r["step_gaps"]]
        res.append(
            {
                "arm": f"{arm}-{b['arm']}", "job": job, "single_arm": s_arm, "single_job": single[0]["job"], "n": b["requests"],
                "dev_per_clip_s": b["dev_per_clip_s"], "ready_per_clip_s": b["ready_per_clip_s"], "single_s": round(one_call, 3),
                "gap_s": round(b["dev_per_clip_s"] - one_call, 3), "gap_by_stage": {k: round(v, 3) for k, v in gap.items()},
                "call_min_s": b["call_min_s"], "call_max_s": b["call_max_s"], "forward_s": b["forward_s"],
                "export_s": b["export_mean_s"], "host_s": b["host_mean_s"], "tail_s": round(b["ready_s"] - b["dev_s"], 3),
                "same_frames": [same, len([r for r in ready if r["seed"] in seen])], "load1": b["load1"],
                "aiclk": [b["aiclk_min"], b["aiclk_max"]], "sol": b["sol"], "switches": b["switches"],
            }
        )
        stages = ", ".join(f"{k} {v:+.2f}" for k, v in gap.items() if abs(v) >= 0.005) or "none over 0.005 s"
        print(
            f"10 at once, ours {MODEL[arm]} {b['kind']} 10 s, {NAME[b['arm']]}, job {job}, {b['requests']} requests seeds "
            f"{b['seeds'][0]}-{b['seeds'][1]}: {b['dev_per_clip_s']:.2f} s a clip to the end of device work, "
            f"{b['ready_per_clip_s']:.2f} s to the last finished file (first submit to last end / {b['requests']}); single clip "
            f"{one_call:.2f} s (job {single[0]['job']}); gap {b['dev_per_clip_s'] - one_call:+.2f} s by stage: {stages}; calls "
            f"{b['call_min_s']:.2f}-{b['call_max_s']:.2f} s, {b['forward_s']:.3f} s a forward; export {b['export_mean_s']:.2f} s a "
            f"clip on the host thread, last file {b['ready_s'] - b['dev_s']:.2f} s after the last device end; frames equal to the "
            f"single clips of the same seeds: {same} of {len([r for r in ready if r['seed'] in seen])}; load {b['load1']:.0f}, "
            f"AICLK {b['aiclk_min']}"
        )
    if "--json" in sys.argv:
        print(json.dumps(res))


if __name__ == "__main__":
    main()
