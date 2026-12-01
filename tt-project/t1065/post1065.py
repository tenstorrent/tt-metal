#!/usr/bin/env python3
"""t1065 step 3: the time split of the stream clip from a label's results.jsonl, as a table and a one-line note.

  post1065.py <commit12> <s10|s4> [--post]

Reads /home/smarton/fasth3/data/t1065/out/<commit12>-<label>/{results,events}.jsonl (drive_t1065.py's records).
Writes split-<label>.txt beside this file (the table, the per-clip rows, fasth3_ab's own table and the reconcile
lines) and prints the note. --post: posts the note once with `ttp note` (marker split-<label>.posted) and records
the progress. No clip is opened: times only. CPU only, a second of work.
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fasth3_ab  # noqa: E402

P = HERE.parent
DATA = Path(os.environ.get("T1065_OUT", "/home/smarton/fasth3/data/t1065/out"))
SPLIT = Path(os.environ.get("T1065_SPLIT", str(HERE)))  # where split-<label>.txt goes (a test sets both)
MODE = {"d3": "ddds", "d2": "ddss", "d1": "dsss"}
SECONDS = {"s10": 10, "s4": 4}
SECTION = {"encoder": "prompt encode (text + both frames' vision tokens)", "vae_encode": "start- and last-frame VAE encode",
           "audio": "audio decode"}
COMMIT_URL = "https://github.com/tenstorrent/tt-metal/commit/"
TARGET_10S = 3.7


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else float("nan")


def total(r):
    return r["wall_s"] + r.get("video_result_s", 0.0)


def forwards(r):
    se = r["step_end_s"]
    return [se[0]] + [se[i] - se[i - 1] for i in range(1, len(se))]


def stages(r):
    """One clip's time in named stages that sum to total(r). Forward 1 holds the denoise set-up."""
    sec = r["sections_s"]
    out = {}
    for key in ("encoder", "vae_encode"):
        if key in sec:
            out[SECTION[key]] = sec[key]
    for i, f in enumerate(forwards(r)):
        out["forward %d (%s%s)" % (i + 1, "dense" if r["sol_flags"][i] == "d" else "sparse", ", set-up inside" if i == 0 else "")] = f
    out["denoise, outside the forwards"] = sec["denoising"] - r["step_end_s"][-1]
    if "audio" in sec:
        out[SECTION["audio"]] = sec["audio"]
    ab = fasth3_ab.split(r)
    if ab["decode device"] or ab["decode joining"]:
        out["video VAE decode: device"] = ab["decode device"]
        out["video VAE decode: joining the chunks (host)"] = ab["decode joining"]
        out["video VAE decode: other"] = ab["decode other"]
    else:
        out["video VAE decode (not split: no phase lines)"] = sec.get("vae", 0.0)
    for key in sec:
        if key not in ("encoder", "vae_encode", "denoising", "audio", "vae"):
            out["section %s" % key] = sec[key]
    out["rest (between the sections, and the wait for the frames)"] = total(r) - sum(sec.values())
    return out


def excess(r, ref_recs):
    """Where a one-off clip's extra time went: its stages more than 0.2 s over the steady mean of the same stage."""
    short = lambda k: k.split(" (")[0]
    ref = {}
    for q in ref_recs:
        for k, v in stages(q).items():
            ref.setdefault(short(k), []).append(v)
    mine = {short(k): v for k, v in stages(r).items()}
    over = sorted(((v - mean(ref.get(k, [0.0])), k) for k, v in mine.items() if v - mean(ref.get(k, [0.0])) > 0.2), reverse=True)
    return ", ".join("%s %.2f s against %.2f s steady" % (k, mine[k], mean(ref.get(k, [0.0]))) for _, k in over) or "no stage more than 0.2 s over its steady mean"


def why(r, r0):
    """Why a one-off clip compiled programs: a rung no earlier clip of the process ran in, or a new prompt length."""
    if r.get("rung") != r0.get("rung"):
        return "its %s packed rows run in the %s-row rung, the other clips in the %s-row rung: it was the first clip of that rung in the process" % (
            r.get("packed_rows"), r.get("rung"), r0.get("rung"))
    return "it was the first prompt of its token length in the process"


def rng(values, fmt="%.2f"):
    values = list(values)
    if not values:
        return "-"
    lo, hi = fmt % min(values), fmt % max(values)
    return lo if lo == hi else "%s-%s" % (lo, hi)


def reconcile(path, arm):
    """fasth3-reconcile's line for an arm against d3: forwards + set-up explain the clip change, or what holds the gap."""
    try:
        a = subprocess.run([sys.executable, str(HERE / "fasth3_ab.py"), "table", str(path), "--reconcile", "d3", arm, "forwards,set-up"],
                           capture_output=True, text=True, timeout=60)
        if a.returncode:
            return "not checked (%s)" % (a.stderr.strip().splitlines() or ["no output"])[-1][:120]
        b = subprocess.run([sys.executable, str(P / "harness/bin/fasth3-reconcile")], input=a.stdout, capture_output=True, text=True, timeout=60)
        return b.stdout.strip() or ("the forwards and set-up explain the clip change within 0.1 s" if b.returncode == 0 else "not checked (exit %d)" % b.returncode)
    except Exception as error:  # the check is a line of the table, never the reason it is not written
        return "not checked (%s)" % type(error).__name__


def main():
    sha, label = sys.argv[1], sys.argv[2]
    post = "--post" in sys.argv[3:]
    root = DATA / ("%s-%s" % (sha, label))
    recs = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines() if line.strip()]
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines() if line.strip()] if (root / "events.jsonl").exists() else []
    counted = fasth3_ab.steady(recs)
    # A counted clip that compiled programs is no steady clip (job 787: the first prompt of a new token length in the
    # process compiled 21 programs in its prompt encode, 4.9 s once). It is left out of every mean and named below.
    oneoff = [r for r in counted if r["programs_after"] - r["programs_before"] > 0]
    steady = [r for r in counted if r["programs_after"] - r["programs_before"] <= 0]
    by = {}
    for r in steady:
        by.setdefault(r["arm"], {})[r["clip"]] = r  # a clip measured twice (a resumed job): the later one
    if not by.get("d3"):
        sys.exit("no steady control (d3) clip in %s" % root)
    secs = SECONDS[label]
    jobs = sorted({str(r.get("job")) for r in recs if r.get("job")})
    base = by["d3"]
    names = list(next(iter(base.values())) and stages(next(iter(base.values()))))
    ctrl = {name: mean(stages(r).get(name, 0.0) for r in base.values()) for name in names}
    ctrl_total = mean(total(r) for r in base.values())
    r0 = next(iter(base.values()))
    load = [e for e in events if e.get("kind") == "load"]
    trace = [e for e in events if e.get("kind") == "audio-trace"]

    out = []
    out.append("t1065: time split of the stream clip, %d s (%d frames), 1344x768" % (secs, r0["frames"]))
    out.append("Mystic 0.25 (v1tm025) at ltx-rt %s, 4 forwards, Sol attention (tau 1.13), start + last frame, warm; blx04 job(s) %s." % (sha, ", ".join(jobs) or "?"))
    out.append("Serving's 2048-row ladder: %s packed rows run in the %s-row rung. Denoise untraced, audio decode traced, yuv420 frames." % (r0.get("packed_rows"), r0.get("rung")))
    if load:
        out.append("Model load %s s%s. Host load %s, free memory %s GB over the counted clips." % (
            rng([e["up_s"] for e in load], "%.0f"), "; audio trace capture %s s" % rng([e["took_s"] for e in trace], "%.1f") if trace else "",
            rng([r["load1"] for r in steady], "%.0f"), rng([r["mem_avail_gb"] for r in steady], "%.0f")))
    out.append("")
    out.append("Control: 3 dense forwards then 1 sparse (ddds, what serving runs), mean of %d clips (%s)" % (len(base), ", ".join(base)))
    out.append("| stage | s | min-max |")
    out.append("|---|---|---|")
    for name in names:
        out.append("| %s | %.2f | %s |" % (name, ctrl[name], rng(stages(r).get(name, 0.0) for r in base.values())))
    out.append("| pipeline call, start to frames in hand (the device is busy) | %.2f | %s |" % (ctrl_total, rng(total(r) for r in base.values())))
    out.append("reconcile: the stages sum to %.2f s; the clip is %.2f s; the residue is the row `rest`." % (sum(ctrl.values()), ctrl_total))
    enc = SECTION["encoder"]
    for r in oneoff:
        out.append("Left out of every mean here, a one-off: %s %s took %.2f s, with %d programs compiled inside it (%s): %s; the same clip in the later arms compiled nothing." % (
            MODE[r["arm"]], r["clip"], total(r), r["programs_after"] - r["programs_before"], excess(r, base.values()), why(r, r0)))
    parts = [r.get("encode_parts_s", {}) for r in base.values()]
    out.append("Inside the prompt encode: building the prompt on the host %.2f s, the vision model's forwards %.2f s. Inside the frame encode: the encode call %.2f s." % (
        mean(p.get("presentation_s", 0.0) for p in parts), mean(p.get("vision_forward_s", 0.0) for p in parts), mean(p.get("keyframe_encode_s", 0.0) for p in parts)))
    exports = [r["export_s"] for r in base.values() if "export_s" in r]
    out.append("After the call, on the host, not in the total: the /v1 export (x264 ultrafast crf 20, no sharpen) %s s." % rng(exports))
    dense = [f for r in base.values() for f in forwards(r)[1:3]]
    out.append("Steady dense forward %.3f s (forwards 2 and 3); set-up inside forward 1 about %.2f s." % (statistics.median(dense), ctrl["forward 1 (dense, set-up inside)"] - statistics.median(dense)))
    sparse = [f for arm in ("d2", "d1") for r in by.get(arm, {}).values() for f in forwards(r)[-1:]]
    if sparse:
        out.append("Steady sparse forward %.3f s (the last forward of the ddss and dsss clips): a dense forward made sparse saves %.2f s." % (
            statistics.median(sparse), statistics.median(dense) - statistics.median(sparse)))
    out.append("")
    out.append("Arms (export of every clip: the /v1 export; times are of the pipeline call; a saving is the mean over the clips both arms have as steady clips)")
    out.append("| arm | H3_SOL_DENSE_STEPS | clips | clip s | min-max | forwards 1 / 2 / 3 / 4 s | saved against ddds s (same clips) | per clip |")
    out.append("|---|---|---|---|---|---|---|---|")
    saved, saved_fw = {}, {}
    clean = Path(tempfile.mkdtemp(prefix="t1065-post-")) / "results.jsonl"  # the records without the one-off clips, for the reconcile
    clean.write_text("".join(json.dumps(r) + "\n" for r in recs if r not in oneoff))
    for arm in ("d3", "d2", "d1"):
        rs = by.get(arm)
        if not rs:
            out.append("| %s | %s | 0 | not run yet | | | | |" % (MODE[arm], arm[1]))
            continue
        fw = [mean(forwards(r)[i] for r in rs.values()) for i in range(4)]
        both = [c for c in rs if c in base]
        diffs = [total(base[c]) - total(rs[c]) for c in both]
        if arm != "d3" and diffs:
            saved[arm] = mean(diffs)
            saved_fw[arm] = mean(sum(forwards(base[c])) - sum(forwards(rs[c])) for c in both)
        out.append("| %s | %s | %d | %.2f | %s | %s | %s | %s |" % (
            MODE[arm], arm[1], len(rs), mean(total(r) for r in rs.values()), rng(total(r) for r in rs.values()),
            " / ".join("%.2f" % f for f in fw), "-" if arm == "d3" or not diffs else "%.2f" % mean(diffs),
            "-" if arm == "d3" else ", ".join("%s %.2f" % (c, d) for c, d in zip(both, diffs))))
    for arm in ("d2", "d1"):
        if arm in by:
            out.append("reconcile %s against ddds: %s" % (MODE[arm], reconcile(clean, arm)))
    out.append("")
    out.append("A change of the dense-forward count between two requests (the first clip of a block against the same clip later in the block)")
    switch = {}
    prev = {}
    for r in recs:
        proc = (r.get("job"), r.get("pid"))
        if r["kind"] == "warm" and prev.get(proc) not in (None, r["arm"]) and r["clip"] in by.get(r["arm"], {}):
            same = by[r["arm"]][r["clip"]]
            wrote = sum(int(m.group(1)) for m in filter(None, map(fasth3_ab.WROTE.search, r.get("log", []))))
            switch[r["arm"]] = total(r) - total(same)
            out.append("- %s -> %s: first clip %.2f s against %.2f s, %+.2f s (forward 1 %+.2f s, first sparse forward %+.2f s); AdaLN rows written %d; programs compiled %d" % (
                MODE.get(prev[proc], prev[proc]), MODE[r["arm"]], total(r), total(same), switch[r["arm"]], forwards(r)[0] - forwards(same)[0],
                forwards(r)[r["dense_steps"]] - forwards(same)[same["dense_steps"]], wrote, r["programs_after"] - r["programs_before"]))
        prev[proc] = r["arm"]
    if not switch:
        out.append("- no such clip yet")
    chain = [r for r in recs if r["kind"] == "chain"]
    if chain:
        out.append("")
        out.append("Second clip of a chained pair (starts on the last decoded frame of the arm's hedgehog seed-42 clip, ends on the source's first frame, seed 142)")
        for r in chain:
            out.append("- %s: %.2f s (forwards %s)" % (MODE[r["arm"]], total(r), " / ".join("%.2f" % f for f in forwards(r))))
    out.append("")
    out.append("Beside the earlier numbers")
    out.append("- run 3723 (10 s, 4 forwards ddds, start frame only): 8.70 s = text encode 0.37 + start-frame encode 0.07 + forward 1 1.92 + 2 x 1.811 dense + 1.291 sparse + video VAE decode 1.28 + audio decode 0.06 + rest 0.08; a dense forward made sparse saved about 0.52 s.")
    out.append("- FastH3 task #979, job 338 (10 s, start + last frame, the tree's own ladder: 82688 rows, host load 39): 9.84 s.")
    out.append("- the chat agent on f302: a 10 s clip holds the device 9.2-9.4 s, a 4 s clip 4.1-4.3 s.")
    best = max(saved.values()) if saved else 0.0
    if label == "s10":
        gap = "gap: the 10 s clip takes %.2f s against the 3.7 s target, %.2f s over; open cuts measured here: %s; with dsss %.2f s over. Quality of the arms is not judged yet." % (
            ctrl_total, ctrl_total - TARGET_10S, ", ".join("%s -%.2f s" % (MODE[a], s) for a, s in saved.items()) or "none yet", ctrl_total - best - TARGET_10S)
    else:
        gap = "gap: the 3.7 s target is for the 10 s clip; the 4 s clip takes %.2f s; open cuts measured here: %s. Quality of the arms is not judged yet." % (
            ctrl_total, ", ".join("%s -%.2f s" % (MODE[a], s) for a, s in saved.items()) or "none yet")
    out.append(gap)
    out.append("")
    out.append("Per clip (every record, in run order)")
    out.append("| kind | arm | clip | seed | clip s | forwards s | encode | frame encode | audio | decode | export | load | free GB | programs |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        sec = r["sections_s"]
        out.append("| %s | %s | %s | %s | %.2f | %s | %.2f | %.2f | %.2f | %.2f | %s | %s | %s | %d |" % (
            r["kind"], MODE[r["arm"]], r["clip"], r["seed"], total(r), " / ".join("%.2f" % f for f in forwards(r)), sec.get("encoder", 0), sec.get("vae_encode", 0),
            sec.get("audio", 0), sec.get("vae", 0), "%.2f" % r["export_s"] if "export_s" in r else "-", r.get("load1"), r.get("mem_avail_gb"),
            r["programs_after"] - r["programs_before"]))
    out.append("")
    out.append("fasth3_ab.py table (the project's own split over the same clips)")
    out.append(fasth3_ab.table([r for r in recs if r not in oneoff]))
    text = "\n".join(out) + "\n"
    (SPLIT / ("split-%s.txt" % label)).write_text(text)

    def s(name):
        return "%.2f" % ctrl[name]

    fw_names = [n for n in names if n.startswith("forward ")]
    decode = [n for n in names if n.startswith("video VAE decode")]
    note = "result: t1065 split, the %d s stream clip (Mystic 0.25 v1tm025 at ltx-rt %s%s, 4 forwards Sol ddds, start + last frame, 1344x768, warm, serving's ladder: %s-row rung; blx04 job %s, mean of %d clips): the pipeline call holds the device %.2f s (%s) = prompt encode %s + start- and last-frame VAE encode %s + forwards %s (set-up inside the first: about %.2f) + denoise other %s + audio decode %s + video VAE decode %.2f (%s) + rest %s. The /v1 export on the host after it: %s s. " % (
        secs, COMMIT_URL, sha, r0.get("rung"), ", ".join(jobs) or "?", len(base), ctrl_total, rng(total(r) for r in base.values()),
        s(SECTION["encoder"]), s(SECTION["vae_encode"]), " + ".join(s(n) for n in fw_names), ctrl["forward 1 (dense, set-up inside)"] - statistics.median(dense),
        s("denoise, outside the forwards"), s(SECTION["audio"]) if SECTION["audio"] in ctrl else "-", sum(ctrl[n] for n in decode),
        ", ".join("%s %s" % (n.split(": ")[-1].split(" (")[0], s(n)) for n in decode) if len(decode) > 1 else "not split",
        s("rest (between the sections, and the wait for the frames)"), rng(exports))
    for arm in ("d2", "d1"):
        if arm in by:
            rs = by[arm]
            note += "H3_SOL_DENSE_STEPS=%s (%s): %.2f s, saves %.2f s a clip on the same clips (%.2f s of it in the forwards)%s. " % (
                arm[1], MODE[arm], mean(total(r) for r in rs.values()), saved.get(arm, float("nan")), saved_fw.get(arm, float("nan")),
                "; the first clip after the change costs %+.2f s" % switch[arm] if arm in switch else "")
    if sparse:
        note += "Steady forwards: dense %.2f s, sparse %.2f s. " % (statistics.median(dense), statistics.median(sparse))
    if chain:
        note += "Chained second clip (starts on the first clip's last frame): %s. " % ", ".join("%s %.2f s" % (MODE[r["arm"]], total(r)) for r in chain)
    for r in oneoff:
        note += "Not in these means, a one-off: %s %s took %.2f s with %d programs compiled inside it (%s): %s. " % (
            MODE[r["arm"]], r["clip"], total(r), r["programs_after"] - r["programs_before"], excess(r, base.values()), why(r, r0))
    note += "Beside: run 3723's record 8.70 s (10 s, start frame only, 0.52 s a dense forward made sparse); the chat agent's 9.2-9.4 s (10 s) and 4.1-4.3 s (4 s) on f302. "
    note += gap + " Full table: %s" % (SPLIT / ("split-%s.txt" % label))
    print(note)
    if not post:
        return
    marker = HERE / ("split-%s.posted" % label)
    if marker.exists():
        print("already posted: %s" % marker.read_text().strip())
        return
    done = subprocess.run(["ttp", "note", note], capture_output=True, text=True, timeout=120)
    print(done.stdout.strip()[-300:], done.stderr.strip()[-300:])
    if done.returncode:
        sys.exit("ttp note failed: exit %d" % done.returncode)
    marker.write_text(subprocess.run(["date", "+%F %H:%M %Z"], capture_output=True, text=True, env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"}).stdout)
    short = "t1065 split of the %d s stream clip posted: ddds %.2f s a clip%s; table %s" % (
        secs, ctrl_total, "".join(", %s saves %.2f s" % (MODE[a], v) for a, v in saved.items()), HERE / ("split-%s.txt" % label))
    for cmd in (["ttp", "progress", "report", "result", "--key", "t1065-split-%s" % label, short], ["ttp", "obligation", "progress", "o350", short]):
        subprocess.run(cmd, capture_output=True, text=True, timeout=120)


if __name__ == "__main__":
    main()
