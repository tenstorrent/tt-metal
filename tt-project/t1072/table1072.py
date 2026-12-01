"""Task 1072: the stage table of the low-res first-forward arms, from the results.jsonl of drive_t1072.py's jobs.

  table1072.py note|full|json <out prefix> <label>...      (<out prefix>-<label>/results.jsonl)

Per arm, over its steady clips: the device hold of a clip (the pipeline call: prompt and frame encode, the forwards,
audio and video decode; the export is not in it), each forward's time with its size and attention (L = a forward at
896x512, d = full size dense, s = full size sparse), the other stages, what the stages leave unexplained, and the
saving against the control on the same seeds. A clip is steady when it began no trace capture and missed no program
cache; warm-up clips and clips that were not steady are left out of the means and named. The control's latents are
compared with blx04 job 788's (task 1066, ltx-rt 8f79ff9811f4, the same clips) to show the control did not change.
"""

import json
import re
import sys
from pathlib import Path

LABELS = ("l10", "l4")
ARMS = ("ctl", "lr1", "lr1c", "lr2", "lr2c")
WHAT = {
    "ctl": "control, no low-res stage",
    "lr1": "1 low-res forward",
    "lr1c": "1 low-res forward, counted as a Sol step",
    "lr2": "2 low-res forwards",
    "lr2c": "2 low-res forwards, counted as Sol steps",
}
ENV = {
    "ctl": "no switch",
    "lr1": "MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3",
    "lr1c": "MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 H3_SOL_COUNT_LOWRES=1",
    "lr2": "MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3",
    "lr2c": "MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3 H3_SOL_COUNT_LOWRES=1",
}
# blx04 job 788 (task 1066, label b): the latents of the same control clips, before this task's change
JOB788 = {
    "fl4-ctl-10s-c4-s42": "dc7065e1c89ad38e",
    "fl4-ctl-10s-c4-s43": "e0ba2fc1bfac6874",
    "fl4-ctl-10s-c1-s42": "17052f75ec8489da",
    "fl4-ctl-10s-ca-s6": "158d99bfe5f2d876",
    "fl4-ctl-4s-c4-s42": "b3c091fd00843d0f",
    "fl4-ctl-4s-c4-s43": "4121e0fb2b55448c",
    "fl4-ctl-4s-c1-s42": "a610d6b680f81bcc",
    "fl4-ctl-4s-ca-s6": "426e3e4e69493806",
}
TARGET = {"10s": 3.7}  # the user's target for a 10 s clip


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def load(prefix, labels):
    """The last record of every clip, the warm-up clips and the clips that were run again, over the labels' jobs."""
    clips, warm, rerun = {}, [], []
    for label in labels:
        p = Path(f"{prefix}-{label}") / "results.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "rerun_after" in r:
                rerun.append((r["name"], r["rerun_after"], clips.get(r["name"], {}).get("render_s")))
            elif r.get("warm_up"):
                warm.append(r)
            elif "error" not in r:
                clips[r["name"]] = r
    return clips, warm, rerun


def rungs(r):
    return [
        int(m.group(1)) for x in r.get("log", []) for m in [re.search(r"packed sequence \d+ -> bucket (\d+)", x)] if m
    ]


def kinds(r):
    """One letter a forward: L at low size, else d or s by the forward's dense flag."""
    low, n = r.get("lowres_forwards", 0), r["forwards"]
    flags = r.get("dense_steps", [])[-n:]
    return "".join("L" if i < low else ("d" if f else "s") for i, f in enumerate(flags))


def steady(r):
    return not r.get("trace_captures") and not r.get("cache_misses")


def parts(r):
    s = r.get("sections_s", {})
    prep = r["to_denoise_s"]
    steps = r["step_s"]
    audio, vae = s.get("audio", 0.0), s.get("vae", 0.0)
    return {
        "clip": r["render_s"],
        "prep": prep,
        "steps": steps,
        "audio": audio,
        "vae": vae,
        "vae_device": r.get("decode_profile", {}).get("device"),
        "other": r["render_s"] - prep - sum(steps) - audio - vae,
    }


def arm_rows(clips, warm, rerun):
    out = []
    clips = {n: r for n, r in clips.items() if re.match(r"fl4-(%s)-\d+s-" % "|".join(ARMS), n)}
    lengths = sorted({n.split("-")[2] for n in clips}, key=lambda x: -int(x[:-1]))
    for length in lengths:
        ctl = {(r["case"], r["seed"]): r for n, r in clips.items() if n.startswith(f"fl4-ctl-{length}-") and steady(r)}
        for a in ARMS:
            stem = f"fl4-{a}-{length}"
            mine = [r for n, r in clips.items() if n.startswith(stem + "-")]
            if not mine:
                continue
            good = [r for r in mine if steady(r)]
            ps = [parts(r) for r in good]
            n_fwd = max((len(p["steps"]) for p in ps), default=0)
            pairs = [(r, ctl[(r["case"], r["seed"])]) for r in good if (r["case"], r["seed"]) in ctl]
            saved = [c["render_s"] - r["render_s"] for r, c in pairs]
            row = {
                "arm": stem,
                "what": WHAT[a],
                "request_env": ENV[a],
                "length": length,
                "clips": len(mine),
                "steady_clips": len(good),
                "left_out": [
                    f"{r['name']} ({len(r.get('trace_captures') or [])} trace captures, {r.get('cache_misses')} cache misses)"
                    for r in mine
                    if not steady(r)
                ],
                "forward_kinds": sorted({kinds(r) for r in mine}),
                "rungs": {f"c{r['case']}-s{r['seed']}": rungs(r) for r in mine},
                "trace_captures": sum(len(r.get("trace_captures") or []) for r in mine),
                "cache_misses": sum(r.get("cache_misses") or 0 for r in mine),
                "clip_s": mean([p["clip"] for p in ps]),
                "clip_range_s": [min(p["clip"] for p in ps), max(p["clip"] for p in ps)] if ps else None,
                "prep_s": mean([p["prep"] for p in ps]),
                "forward_s": [mean([p["steps"][i] for p in ps if len(p["steps"]) > i]) for i in range(n_fwd)],
                "audio_s": mean([p["audio"] for p in ps]),
                "video_decode_s": mean([p["vae"] for p in ps]),
                "video_decode_device_s": mean([p["vae_device"] for p in ps]),
                "other_s": mean([p["other"] for p in ps]),
                "saved_s": mean(saved) if a != "ctl" else None,
                "saved_range_s": [min(saved), max(saved)] if saved and a != "ctl" else None,
                "saved_pairs": len(saved) if a != "ctl" else None,
                "per_clip": {
                    r["name"]: {"clip_s": r["render_s"], "step_s": r["step_s"], "latent_sha256": r.get("latent_sha256")}
                    for r in mine
                },
                "host_load1": mean([r.get("host", {}).get("load1") for r in good]),
            }
            if a == "ctl":
                same = [r["name"] for r in mine if JOB788.get(r["name"]) == r.get("latent_sha256")]
                row["control_same_as_job788"] = f"{len(same)} of {len(mine)}"
            if length in TARGET and row["clip_s"] is not None:
                row["gap_to_target_s"] = row["clip_s"] - TARGET[length]
            out.append(row)
    return out


def warm_line(warm):
    return ", ".join(f"{r['name'].split('_', 2)[2]} {r['render_s']:.1f} s" for r in warm)


def text(rows, warm, rerun, long):
    lines = []
    for row in rows:
        k = "/".join(row["forward_kinds"])
        fw = " / ".join(f2(x) for x in row["forward_s"])
        rung = sorted({"+".join(str(x) for x in v) for v in row["rungs"].values()})
        s = (
            f"{row['arm']} ({row['what']}; forwards {k}; rungs {', '.join(rung)}): clip {f2(row['clip_s'])} s"
            f" over {row['steady_clips']} steady clips"
        )
        if row["clip_range_s"]:
            s += f" ({row['clip_range_s'][0]:.2f}-{row['clip_range_s'][1]:.2f})"
        if row["saved_s"] is not None:
            s += f", saves {row['saved_s']:.2f} s ({row['saved_range_s'][0]:.2f}-{row['saved_range_s'][1]:.2f})"
        s += (
            f"; prompt and frames {f2(row['prep_s'])}, forwards {fw}, audio {f2(row['audio_s'])}, video decode"
            f" {f2(row['video_decode_s'])} (device {f2(row['video_decode_device_s'])}), unexplained {f2(row['other_s'])}"
            f"; trace captures {row['trace_captures']}, cache misses {row['cache_misses']}"
        )
        if "control_same_as_job788" in row:
            s += f"; latents equal job 788's on {row['control_same_as_job788']} clips"
        if "gap_to_target_s" in row:
            s += f"; {row['gap_to_target_s']:.2f} s over the 3.7 s target"
        if row["left_out"]:
            s += f"; left out: {', '.join(row['left_out'])}"
        lines.append(s + ".")
        if long:
            for name, c in row["per_clip"].items():
                lines.append(f"    {name}: {c['clip_s']:.2f} s, forwards {c['step_s']}, latents {c['latent_sha256']}")
    if rerun:
        lines.append(
            "Run again after a clip that was not steady (the first run left out): "
            + ", ".join(f"{n} ({why}; first run {f2(t)} s)" for n, why, t in rerun)
            + "."
        )
    if warm:
        lines.append(f"Warm-up clips, left out (seed 1): {warm_line(warm)}.")
    lines.append(
        "Clip = the pipeline call (the device hold), export not in it; the first forward of a stage carries its set-up;"
        " the driver's audio decode runs untraced (about 0.3 s more than served, in every arm). Attention: Sol as served"
        " (H3_SOL_ATTN=1, 3 dense steps); L = forward at 896x512 (dense), d = dense, s = sparse. Request pattern:"
        " the jobs ran the tree before task 1070's prompt reuse, so every clip of the control and of the arms pays"
        " its prompt encode (as blx04 jobs 787, 788 and 790 did); a served request that repeats its prompt and"
        " frames is about 0.3 s shorter in every arm."
    )
    return ("\n" if long else " ").join(lines)


def main():
    mode, prefix, labels = sys.argv[1], sys.argv[2], sys.argv[3:] or list(LABELS)
    clips, warm, rerun = load(prefix, labels)
    rows = arm_rows(clips, warm, rerun)
    if mode == "json":
        print(
            json.dumps({"arms": rows, "warm_up": [[r["name"], r["render_s"]] for r in warm], "rerun": rerun}, indent=1)
        )
    else:
        print(text(rows, warm, rerun, mode == "full") if rows else "no counted clip on disk yet")


if __name__ == "__main__":
    main()
