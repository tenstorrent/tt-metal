#!/usr/bin/env python3
"""task 1912: write README.md of the Momo folder from the job's own records (no device, no model).

usage: readme1912.py <folder>            # /home/smarton/fasth3/private/flash-sol/momo
Reads records/secs1882.json (made by tt-project/t1882/secs1882.py), the per-clip records, the watcher's clock
lines (records/jobs/momo1.clips, momo1.clk) and the two sha256 lists; prints the `ROWS momo:` lines on stdout.
"""
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1])
LAB = "t1912momo-served"
REC = D / "records"
BOX, JOB, TARGET, BAR = "yyz2-d30u08", 308, 8.0, 8.0
SETTING = {
    ("f6", "d5"): "1. 6 forwards, all dense",
    ("f6", "d0"): "2. arm A: 6 forwards, forwards 3 to 6 sparse",
    ("f4", "d3"): "3. 4 forwards, all dense",
    ("f4", "d0"): "4. arm B: 4 forwards, forwards 3 and 4 sparse",
}
SHORT = {("f6", "d5"): "6 dense", ("f6", "d0"): "arm A", ("f4", "d3"): "4 dense", ("f4", "d0"): "arm B"}
KEYS = {
    ("f6", "d5"): "`H3_SOL_DENSE_JOB=1`; `MINIMAX_H3_FLASH_STEPS_JOB` unset; no `num_inference_steps` passed",
    ("f6", "d0"): "`H3_SOL_SPARSE_STEPS_JOB=2-6`; `MINIMAX_H3_FLASH_STEPS_JOB` unset; no `num_inference_steps` passed",
    ("f4", "d3"): "`H3_SOL_DENSE_JOB=1`; `MINIMAX_H3_FLASH_STEPS_JOB=4`; `num_inference_steps=7`",
    ("f4", "d0"): "`H3_SOL_SPARSE_STEPS_JOB=2-4`; `MINIMAX_H3_FLASH_STEPS_JOB=4`; `num_inference_steps=7`",
}


def pst(iso):
    t = datetime.datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ") - datetime.timedelta(hours=8)
    return t.strftime("%H:%M:%S PST")


def shas(path):
    out = {}
    for line in path.read_text().split("\n"):
        m = re.match(r"([0-9a-f]{64})\s+\*?(\S+)", line)
        if m:
            out[Path(m.group(2)).name] = m.group(1)
    return out


def clocks():
    """ordinal -> (epoch, load, 'min-max MHz, n of 32 at 1350')"""
    out = {}
    for line in (REC / "jobs" / "momo1.clips").read_text().split("\n"):
        m = re.match(r"clip (\d+) (\d+) load ([0-9.]+) clk (.*)", line)
        if not m:
            continue
        pairs = [(int(a), int(b)) for a, b in re.findall(r"(\d+)x(\d+)", m.group(4))]
        lo, hi = min(b for _, b in pairs), max(b for _, b in pairs)
        top = sum(a for a, b in pairs if b == 1350)
        out[int(m.group(1))] = (int(m.group(2)), float(m.group(3)), f"{lo}-{hi}" if lo != hi else f"{lo}", top)
    return out


secs = json.loads((REC / "secs1882.json").read_text())
rows = secs[LAB]
box_sha, here_sha = shas(REC / "box-sha256.txt"), shas(REC / "here-sha256.txt")
clk = clocks()
start_line = (REC / "jobs" / "momo1.clk").read_text().strip().split("\n")[0]
m0 = re.search(r"load ([0-9.]+)", start_line)
prev_load = float(m0.group(1)) if m0 else float("nan")

clips = []
for n, (name, r) in enumerate(rows.items(), 1):  # the file keeps the job's order
    tok = name[len(LAB) + 1 :]
    m = re.match(r"(w?)momos-n243-(f\d)-e-s(\d+)-(d\d)$", tok)
    assert m, tok
    rec = json.loads((REC / LAB / f"{name}.json").read_text())
    f = f"{name}.mp4"
    assert (D / f).is_file(), f
    assert box_sha[f] == here_sha[f] == hashlib.sha256((D / f).read_bytes()).hexdigest(), f
    kind = (m.group(2), m.group(4))
    proof = bool(r["edge_ok"]) and bool(r["dense_ok"]) and bool(rec.get("sdpa_arm_ok"))
    c = dict(
        n=n, file=f, warm=bool(m.group(1)), kind=kind, seed=int(m.group(3)), call=r["call_s"], fw=r["fw"],
        setup=r["setup"], gaps=r["gaps"], tail=r["tail"], audio=r["audio"], decode=r["decode"], resid=r["resid"],
        export=r["export_s"], load0=prev_load, load1=r["load1"], padded=r["padded"], rows=r["rows"],
        noise=str(r["noise"]), commit=rec["tree"], build=rec["build"], at=pst(r["at"]), proof=proof,
        sha=here_sha[f], size=(D / f).stat().st_size, clk=clk.get(n), sigmas=rec["grid"], pat=r["kind"],
        steps_env=rec.get("steps_job_env"), steps_passed=rec.get("steps_passed"), mode=rec["mode"],
        start=rec["start_picture"], end=rec["end_picture"], request=rec["request"], fps=rec["fps"],
    )
    c["clean"] = proof and c["load0"] < BAR and c["load1"] < BAR
    prev_load = r["load1"]
    clips.append(c)

by_seed = {}
for c in clips:
    if not c["warm"]:
        by_seed.setdefault(c["seed"], set()).add(c["noise"])
assert all(len(v) == 1 for v in by_seed.values()), by_seed  # the four settings of a seed start from one noise
ORDER = [("f6", "d5"), ("f6", "d0"), ("f4", "d3"), ("f4", "d0")]
timed = sorted((c for c in clips if not c["warm"]), key=lambda c: (c["seed"], ORDER.index(c["kind"])))
warm = [c for c in clips if c["warm"]]


def fw(c):
    return " ".join("%.2f" % x for x in c["fw"])


def clock(c):
    if not c["clk"]:
        return "no read"
    late = " (read at 11:55:52 PST, after the clip)" if c["n"] <= 5 else ""
    return f"{c['clk'][2]} MHz, {c['clk'][3]} of 32 chips at 1350{late}"


def trow(c):
    return "| `%s` | %s | %d | %.2f | %s | %.2f | %.2f | %d (%d) | %.1f / %.1f | %s | %+.2f |" % (
        c["file"], SETTING[c["kind"]] if not c["warm"] else SHORT[c["kind"]] + " (warm clip, not timed)", c["seed"],
        c["call"], fw(c), c["setup"], c["decode"], c["padded"], c["rows"], c["load0"], c["load1"],
        "yes" if c["clean"] else "no", c["call"] - TARGET)


def prow(c):
    return "| `%s` | %s | `%s` | `%s` | %d | %s | %s | %d | `%s` |" % (
        c["file"], BOX, c["commit"][:12], c["build"], JOB, clock(c), c["at"], c["size"], c["sha"])


HEAD = ("| file | setting | seed | seconds a clip | seconds of each forward | set-up s | decode s | padded length (rows) "
        "| host load, clip start / end | clean | against 8.0 s |\n|---|---|---|---|---|---|---|---|---|---|---|")
PHEAD = ("| file | box | tt-metal commit | build | broker job | AICLK at the clip's end | record written | bytes "
         "| sha256 |\n|---|---|---|---|---|---|---|---|---|")
s42 = [c for c in timed if c["seed"] == 42]
rest = [c for c in timed if c["seed"] != 42]
one = s42[0]
L = []
L.append("# Momo start + end clips on HyperFlow Flash at task 1882's four settings (task 1912)")
L.append("")
L.append("Made 2026-12-14 by FastH3 task 1912 for the owner's agent's page (message id 6036). One broker job (%d) on %s, "
         "sent 11:52:25 PST, started 11:53:34 PST, ended 11:57:38 PST (247 s, rc 0), one model load for all clips. "
         "Runner, device parameters and noise rule are task 1882's (its kit, arm `nvsched`, copied; only the case, the "
         "label and the folder differ)." % (JOB, BOX))
L.append("")
L.append("Every clip: 10 s (243 frames at 24 fps), 1344x768, %s, h264 yuv420p + aac, written by the job and copied "
         "here unchanged (no re-encode; sha256 equal on the box and here for all %d files, lists in `records/`)." % (
             one["mode"], len(clips)))
L.append("")
L.append("## The four clips asked for (seed 42)")
L.append("")
L.append(HEAD)
L += [trow(c) for c in s42]
L.append("")
L.append("## Seeds 43 and 44 (same job, on the same model load)")
L.append("")
L.append(HEAD)
L += [trow(c) for c in rest]
L.append("")
L.append("## Warm clips (not timed: the first clip of the process and the first 4-forward clip)")
L.append("")
L.append(HEAD)
L += [trow(c) for c in warm]
L.append("")
L.append("A warm clip is the same request as its seed-42 arm clip and came out bit-identical to it (same sha256 of "
         "the frames in the records): `%s` = arm A seed 42, `%s` = arm B seed 42. Use the timed files." % (
             warm[0]["file"], warm[1]["file"]))
L.append("")
L.append("## Per clip: box, commit, build, job, chip clock, file hash")
L.append("")
L.append(PHEAD)
L += [prow(c) for c in timed + warm]
L.append("")
L.append("- Box: %s (32 chips), through tt-buddy's broker, preemptable, limit 600 s." % BOX)
L.append("- tt-metal commit `%s` (tree `tree-bd5ff4ccf50e` on the box), build `%s`: the tree and build of task "
         "1882's first + last rows." % (one["commit"], one["build"]))
L.append("- AICLK: %s. The watcher's reads for the first five clips of the job (both warm clips and the seed-42 "
         "clips 6 dense, arm A and 4 dense) were all taken at 11:55:52 PST, after those clips, because the watcher sat in its "
         "load gate; they are not reads at those clips' ends. Raw lines: `records/jobs/momo1.clips`, `momo1.clk`." % (
             "at the job's start all 32 chips at 800 MHz (`%s`), 1112-1350 MHz at the reads during the clips" % start_line[:22].strip()))
L.append("- Padded length: every clip ran at %d tokens for %d rows of its own (`padded (rows)` above)." % (
    one["padded"], one["rows"]))
L.append("")
L.append("## Seconds: what they are, and how they add up")
L.append("")
L.append("`seconds a clip` is the pipeline call on the device (set-up, the forwards, audio and video decode), without "
         "model load and without the mp4 export (0.21-0.27 s a clip, host side, listed in `records/secs1882.json`). "
         "Per row: set-up + forwards + between forwards + tail + audio decode + video decode + rest = seconds a clip.")
L.append("")
L.append("| clip | set-up | forwards (sum) | between | tail | audio | decode | rest | = call |\n|---|---|---|---|---|---|---|---|---|")
for c in timed:
    L.append("| %s seed %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
        SHORT[c["kind"]], c["seed"], c["setup"], sum(c["fw"]), c["gaps"], c["tail"], c["audio"], c["decode"],
        c["resid"], c["call"]))
L.append("")
L.append("A dense forward takes 2.13-2.17 s and a sparse one 1.52-1.53 s on every clip. The seed-42 6-dense clip is the "
         "first clip after the sparse warm clip and its set-up is 0.57 s against 0.20-0.23 s on the others (14.88 s "
         "against 14.62 and 14.64 s at seeds 43 and 44); nothing else differs by clip order.")
L.append("")
mean = lambda k: sum(c["call"] for c in timed if c["kind"] == k) / 3
L.append("Mean of the three seeds: 6 dense %.2f s, arm A %.2f s, 4 dense %.2f s, arm B %.2f s. Task 1882's own first + "
         "last rows on this tree: arm A 12.08 s, arm B 9.05 s." % tuple(mean(k) for k in ORDER))
L.append("")
L.append("## Against the target of 8.0 s for the 10 s clip")
L.append("")
L.append("No setting is under 8.0 s on this request: arm B is %.2f s (%+.2f s), 4 dense %.2f s (%+.2f s), arm A %.2f s "
         "(%+.2f s), 6 dense %.2f s (%+.2f s) at seed 42. The open cut on record is task 1882's arm C (arm B with its "
         "first forward at two-thirds size): not rendered with start + end pictures, there or here; task 1882's "
         "estimate from its text rows is about 7.8 s a clip, which would leave arm B's gap of %.2f s closed by about "
         "0.2 s. That is an estimate, not a measurement." % (
             s42[3]["call"], s42[3]["call"] - TARGET, s42[2]["call"], s42[2]["call"] - TARGET, s42[1]["call"],
             s42[1]["call"] - TARGET, s42[0]["call"], s42[0]["call"] - TARGET, s42[3]["call"] - TARGET))
L.append("")
L.append("## Clean yes / no")
L.append("")
L.append("Rule (the quiet kit's bar, as in task 1882): the clip's proof lines pass and the host's 1-minute load is "
         "under 8 at the clip's start (the read of the clip before it) and at its end (its own record). The proof "
         "lines pass on all %d clips (the dense and sparse forwards are the ones asked for, the edge blocks 0, 1, 45 "
         "and 46 stay dense, the attention-settings check passes). Host load: 14.2 after the model load and first warm clip, "
         "7.2-7.9 from 11:55:52 to 11:56:16 PST, then 8.4-12.6. So only %s are clean. The forwards run on the device and "
         "did not move with the load (2.13-2.17 s and 1.52-1.53 s throughout); the load shows in the host-side parts "
         "only." % (len(clips), " and ".join("%s seed %d" % (SHORT[c["kind"]], c["seed"]) for c in timed if c["clean"])
                    or "none"))
L.append("")
L.append("## Inputs")
L.append("")
L.append("- Prompt: `/tmp/momo-case/prompt.txt`, 1233 bytes, sha256 "
         "`ec9cec8320ee02dbcfd0c962251bf1142a1e82a15b1ac3abb59687a8a6a5bdf4`, passed byte for byte (the kit's cases "
         "file holds the same string; no prefix, suffix or trim).")
L.append("- Picture: `/tmp/momo-case/home.png`, 1344x768, 854097 bytes, sha256 "
         "`a2bb84aee42272cba2a29f1aecc447dfe996700a36f65e476740ccd614988c9f`, copied to the box (sha256 equal there) "
         "and used as both the start and the end picture (`image=` and `last_image=`).")
L.append("- What the runner did with the picture: it opens it as RGB and hands it to the pipeline; at this commit the "
         "pipeline's keyframe step leaves a picture that already has the clip's size (1344x768) as it is: no resize, "
         "no pad, no crop, for both pictures.")
L.append("- Request: %s, %d fps, seed as in the row. No stored user request was opened for this; the two inputs above "
         "are all the job read." % (json.dumps(one["request"]), one["fps"]))
L.append("")
L.append("## Noise")
L.append("")
L.append("Task 1882's rule: the pipeline's own start noise for `torch.Generator().manual_seed(seed)`. The four "
         "settings of a seed start from the same noise (sha256 of the noise in the records: %s)." % ", ".join(
             "seed %d `%s`" % (s, sorted(v)[0][:12]) for s, v in sorted(by_seed.items())))
L.append("")
L.append("## Exact keys of each setting")
L.append("")
L.append("Process keys, the same for all clips (task 1882's arm file `nvsched`): `H3_SOL_ATTN=1`, `H3_SOL_TAU=1.25`, "
         "`H3_SOL_DENSE_STEPS=2`, `H3_SOL_DENSE_LAYERS=2`, `T1882_EDGE_LAST=2` (the runner's own key: the last two "
         "blocks stay dense as well, so blocks 0, 1, 45 and 46 are dense on a sparse forward). Model: HyperFlow Flash "
         "(`MiniMaxH3FlashPipeline`), no adapter, everything else at the tree's defaults.")
L.append("")
L.append("Per clip, set by the runner before the call:")
L.append("")
for k in ORDER:
    c = next(x for x in s42 if x["kind"] == k)
    L.append("- %s (`%s`, forwards dense/sparse %s): %s. Step grid in the record: %s." % (
        SETTING[k], "-".join(k), c["pat"], KEYS[k], ", ".join("%.4f" % x for x in c["sigmas"])))
L.append("")
L.append("## Files")
L.append("")
L.append("- `t1912momo-served-momos-n243-<f6|f4>-e-s<seed>-<d5|d0|d3>.mp4`: the clips, flat in this folder "
         "(`f6-d5` 6 dense, `f6-d0` arm A, `f4-d3` 4 dense, `f4-d0` arm B; `wmomos` = warm clip).")
L.append("- `records/t1912momo-served/`: the runner's records (one `.json` a clip, `results.jsonl`, `run.log`, "
         "`sol1736.jsonl` with the per-forward attention rows).")
L.append("- `records/jobs/`: the job's log and the watcher's load and chip-clock lines.")
L.append("- `records/secs1882.json`: the seconds split a clip (task 1882's script on these records).")
L.append("- `records/box-sha256.txt`, `records/here-sha256.txt`: sha256 of the 14 clips on the box and here.")
L.append("- The kit and the scripts that made this folder: `tt-project/t1912/` in the project tree.")
L.append("")
L.append("## Whole or broken")
L.append("")
L.append("Looked once at frames 0, 121 and 242 of the four seed-42 clips: none is black, garbage or the wrong size "
         "(1344x768, 243 frames, sound track present; mean luma 114-115 at all three frames). No verdict on the "
         "pictures beyond that.")
L.append("")
(D / "README.md").write_text("\n".join(L))

print("ROWS momo: %s (job %d on %s, tt-metal %s, build %s)" % (D, JOB, BOX, one["commit"][:12], one["build"]))
for c in timed:
    print("%s s%d: %.2f s a clip (%+.2f to 8.0 s), forwards %s, set-up %.2f, decode %.2f, load %.1f/%.1f, clean %s, %s" % (
        SHORT[c["kind"]], c["seed"], c["call"], c["call"] - TARGET, fw(c), c["setup"], c["decode"], c["load0"],
        c["load1"], "yes" if c["clean"] else "no", c["file"]))
