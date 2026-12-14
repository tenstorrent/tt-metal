#!/usr/bin/env python3
"""Task 1879's on_pass_cmd: the model-free end, once the scoring chain has ended.

Run from the project root by the daemon after wake1879.sh passes. It does what is left and needs no judgement:
  1. checks that the chain ended with rc 0 and that no row of case B-fl or of the Flash voice clips is missing;
  2. adds case B-fl's rows to this task's own section of the nvidia-schedule TABLE.md (no other section touched);
  3. sends case B-fl's rows to ltx-rt-mac as the answer to its note, and files the `ROWS vbench nvidia sched fl:` line;
  4. writes the Flash voice rows to ROWS-voice.md and files the `ROWS vbench flash fl voice:` line;
  5. writes the task's `done` hand-off to $TTP_RESULT.
Each step leaves a marker `sent.<step>` in the data folder, so a second run repeats nothing. Any failure prints why and
exits 1, which wakes a run with that line. `--dry` prints the texts and writes or sends nothing.
"""
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("ROWS1879_DEC", "6")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rows1879 as R  # noqa: E402

ROOT = "/home/smarton/fasth3/tt-metal"
DATA = "/home/smarton/fasth3/data/t1879"
RC = ROOT + "/tt-project/state/runs/7418/chain1879.rc"
TABLE = "/home/smarton/fasth3/private/flash-sol/nvidia-schedule/TABLE.md"
HEAD = "## VBench rows of the first + last cases"
VOICE = DATA + "/ROWS-voice.md"
TTP = ROOT + "/tt-project/harness/bin/ttp"
REPLY = "5bcf94692d604a20"
AF_NOTE = "7789576e0f9c4a61"
PROTO = ["subject_consistency", "background_consistency", R.TF, "motion_smoothness"]
SEEDS = (42, 43, 44)
DRY = "--dry" in sys.argv


def fail(why):
    print("task 1879 finish: " + why)
    sys.exit(1)


def now():
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    return time.strftime("%H:%M PST %m-%d")


def marker(name):
    return os.path.join(DATA, "sent." + name)


SETUP = ("The clips were rendered before the clip set-up dependence on ltx-rt was found (FastH3 task #1908, open): "
         "the same request can give two different clips, depending on what the process did before its first forward. "
         "Where an arm and its twin came from processes with different set-ups, part of their difference is that "
         "fault's and not the arm's; these rows cannot tell the two apart.")


def once(name, step):
    """Run a step unless its marker is there; the marker is written only after the step passed."""
    if os.path.exists(marker(name)):
        return
    step()
    if not DRY:
        open(marker(name), "w").write(now() + "\n")


def note(text, reply=None):
    text = " ".join(text.split())
    if len(text) > 3900:
        fail("a note is %d characters long, over the 4,000 limit" % len(text))
    if DRY:
        print("--- note%s (%d characters)\n%s" % (" to ltx-rt-mac" if reply else "", len(text), text))
        return
    cmd = [TTP, "note"] + (["--reply", reply] if reply else []) + [text]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode not in (0, 3):  # 3: a guard dropped it as a repeat, so it is already there
        fail("`ttp note%s` ended with rc %d: %s" % (" --reply" if reply else "", p.returncode,
                                                    (p.stdout + p.stderr).strip()[-300:]))


def case_rows(case):
    """{dimension: {seed: (arm, dense)}} of one case; fails when a value is missing."""
    out = {}
    for _, seed, dim, a, d in R.nvsched_rows(case):
        if a is None or d is None:
            fail("case %s has no %s row at seed %d (chain log: %s/chain.log)" % (case, dim, seed, DATA))
        out.setdefault(dim, {})[seed] = (a, d)
    return out


def read(rows):
    """The count sentence against the protocol's line, from the rows alone."""
    below = {dim: [s for s in SEEDS if rows[dim][s][0] < rows[dim][s][1]] for dim in PROTO}
    n = sum(len(v) for v in below.values())
    if not n:
        txt = "on the protocol's four dimensions the arm is at or above its dense twin on all 12 entries"
    else:
        parts = ["%s at seed%s %s" % (dim, "s" if len(v) > 1 else "", ", ".join(str(s) for s in v))
                 for dim, v in below.items() if v]
        gap, dim, seed = min((rows[dim][s][0] - rows[dim][s][1], dim, s) for dim in PROTO for s in SEEDS)
        txt = ("on the protocol's four dimensions the arm is below its dense twin on %d of the 12 entries (%s) and at "
               "or above on %d; the largest gap is %s at seed %d, %+.6f" % (n, "; ".join(parts), 12 - n, dim, seed, gap))
    rng = ["%.6f on %s" % (max(rows[dim][s][1] for s in SEEDS) - min(rows[dim][s][1] for s in SEEDS), dim)
           for dim in ("subject_consistency", "background_consistency")]
    return n, txt, "the dense twins themselves differ from seed to seed by up to %s and %s" % tuple(rng)


def diffs(rows, dim, dec=6):
    return " / ".join("%+.*f" % (dec, rows[dim][s][0] - rows[dim][s][1]) for s in SEEDS)


def capture(fn, *args):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def voice():
    """{what: {dimension: {seed: (arm, twin)}}}; fails when a value is missing."""
    out = {}
    for seed, what, _, dim, a, t in R.voice_rows():
        if a is None or t is None:
            fail("the Flash voice clips have no %s row for `%s` at seed %d" % (dim, what, seed))
        out.setdefault(what, {}).setdefault(dim, {})[seed] = (a, t)
    want = {"voice, 6 forwards": 3, "voice, 4 forwards": 3, "prompt-form arm, 6 forwards": 1}
    for what, n in want.items():
        got = len(out.get(what, {}).get(R.DIMS[0], {}))
        if got != n:
            fail("the Flash voice rows of `%s` cover %d seeds, not %d" % (what, got, n))
    return out


def vdiffs(v, what, dim, dec=4):
    return " / ".join("%+.*f" % (dec, v[what][dim][s][0] - v[what][dim][s][1]) for s in sorted(v[what][dim]))


def main():
    try:
        rc = open(RC).read().strip()
    except OSError:
        fail("the chain has no rc file yet (%s)" % RC)
    if rc != "0":
        tail = subprocess.run(["tail", "-n", "3", DATA + "/chain.log"], capture_output=True, text=True).stdout
        fail("the scoring chain ended with rc %s; last lines of its log: %s" % (rc, tail.strip()[-600:]))
    a, b, v = case_rows("A-fl"), case_rows("B-fl"), voice()
    na, read_a, _ = read(a)
    nb, read_b, scale_b = read(b)
    t = now()
    order = PROTO + ["imaging_quality"]

    def table_bf():
        text = open(TABLE).read()
        heads = [line for line in text.splitlines() if line.startswith("## ")]
        if not heads or not heads[-1].startswith(HEAD):  # another section was added after ours: a section of our own
            sec = "\n%s, case B-fl (FastH3's scorer on yyz2-d26u08 CPUs, 12-14)\n\nSame scorer, clips and limits as " \
                  "the section `%s` above.\n" % (HEAD, HEAD)
        else:
            sec = ""
        sec += ("\nCase B-fl (first + last, the 4-step grid), written %s by the task's finish script:\n\n%s\n"
                "How to read it: %s. For scale: %s. imaging_quality is outside the protocol's list: arm minus dense "
                "%s at seeds 42 / 43 / 44.\n" % (t, capture(R.cmd_nvsched, "B-fl"), read_b, scale_b,
                                               diffs(b, "imaging_quality")))
        if DRY:
            print("--- added to %s\n%s" % (TABLE, sec))
            return
        with open(TABLE, "a") as f:
            f.write(sec)

    once("bf-table", table_bf)

    seeds_txt = " ".join(
        "Seed %d: %s." % (s, "; ".join("%s %.6f / %.6f / %+.6f" % (dim, b[dim][s][0], b[dim][s][1],
                                                               b[dim][s][0] - b[dim][s][1]) for dim in order))
        for s in SEEDS)
    mac = ("ROWS vbench nvidia sched fl: case B-fl of your acceptance protocol is scored (arm A first + last on the "
           "4-step grid, label t1882bf-served: arm DDSS against its dense twin DDDD, seeds 42-44, 10 s 1344x768, equal "
           "CRF-23 encodes of the raw exports; same scorer and host as case A-fl in our note %s, scorer repeatability "
           "0.000000 on the same bytes, so the sign of each difference counts). Rows are arm / dense / arm minus dense, "
           "no averages. %s Read against your line: %s. For scale, %s. The verdict is yours; we give none. Limits as "
           "in the A-fl note: temporal_flickering has no parity run against our earlier scorer on blx04 and VBench "
           "means it for static scenes; one clip was scored three times, not every clip. One more limit, for both cases: "
           "%s With this all 12 clips of the "
           "list are scored; none is queued. Full table on blx04: %s, the last section. [Authored by AI]"
           % (AF_NOTE, seeds_txt, read_b, scale_b, SETUP, TABLE))
    once("bf-mac", lambda: note(mac, REPLY))
    once("bf-note", lambda: note(
        "ROWS vbench nvidia sched fl: case B-fl (arm A first + last, the 4-step grid) is scored and its rows went to "
        "ltx-rt-mac at %s; with case A-fl all 12 clips of the list are scored. Arm minus dense at seeds 42 / 43 / 44: "
        "%s. Below dense on the protocol's four dimensions: %d of 12 entries in case A-fl, %d of 12 in case B-fl "
        "(scorer repeatability 0.000000). No verdict of ours. Table: last section of %s."
        % (t, ", ".join("%s %s" % (dim, diffs(b, dim)) for dim in order), na, nb, TABLE)))

    def voice_file():
        R.DEC = 6
        with open("/dev/stdout" if DRY else VOICE + ".tmp", "w") as f:
            f.write("# VBench rows of the Flash first + last voice clips (task 1870's clips, scored by task 1879)\n\n"
                    "Written %s. Scorer: FastH3's VBench on yyz2-d26u08 CPUs (parity with blx04's scorer: difference "
                    "0.0 on subject_consistency, background_consistency and imaging_quality). Each voice arm beside "
                    "its twin of the same seed without a voice; twin t6 has 6 forwards, t4 has 4. The scorer repeats "
                    "exactly on the same bytes (one clip of the schedule list, three scorings).\n\n%s"
                    % (t, capture(R.cmd_voice)))
        if not DRY:
            os.replace(VOICE + ".tmp", VOICE)

    once("voice-file", voice_file)
    vtxt = "; ".join("%s%s: %s" % (what, " (seed 42 only)" if len(v[what][R.DIMS[0]]) == 1 else "",
                                   ", ".join("%s %s" % (dim, vdiffs(v, what, dim, 6)) for dim in R.DIMS))
                     for what in v)
    once("voice-note", lambda: note(
        "ROWS vbench flash fl voice: the Flash first + last voice clips of task 1870 are scored (13 clips, seeds "
        "42-44, FastH3's VBench on yyz2-d26u08 CPUs). Voice arm minus its twin without a voice, at seeds 42 / 43 / 44: "
        "%s. Arm and twin values: %s. Limit: %s" % (vtxt, VOICE, SETUP)))

    lines = ["| case | dimension | seed 42 | seed 43 | seed 44 |", "|---|---|---|---|---|"]
    for name, rows in (("A-fl (6 forwards)", a), ("B-fl (4-step grid)", b)):
        for dim in order:
            lines.append("| %s | %s | %s |" % (name, dim, " | ".join(
                "%+.6f" % (rows[dim][s][0] - rows[dim][s][1]) for s in SEEDS)))
    vlines = ["| arm | dimension | seed 42 | seed 43 | seed 44 |", "|---|---|---|---|---|"]
    for what in v:
        for dim in R.DIMS:
            cells = ["%+.4f" % (v[what][dim][s][0] - v[what][dim][s][1]) if s in v[what][dim] else "not rendered"
                     for s in SEEDS]
            vlines.append("| %s | %s | %s |" % (what, dim, " | ".join(cells)))
    message = (
        "Everything this task had to score is scored on yyz2-d26u08; nothing is left in a queue.\n\n"
        "**Arm A first + last (ltx-rt-mac's acceptance protocol).** The scorer repeats exactly: one clip scored three "
        "times on the same bytes gave the same value on all five dimensions, so every difference is the clips' own. "
        "Arm minus its dense twin:\n\n%s\n\n"
        "Case A-fl: %s. Case B-fl: %s. For scale in case B-fl, %s. imaging_quality is not on the protocol's list. "
        "Both cases went to ltx-rt-mac as answers to its note; it decides, we give no verdict. Rows with the arm and "
        "dense values: last section of %s.\n\n"
        "**Flash first + last with a voice (task #1870's clips).** Voice arm minus its twin without a voice:\n\n%s\n\n"
        "Arm and twin values: %s.\n\n"
        "**Scoring route.** yyz2-d26u08 is the scoring host: its parity clip gave the same three fast dimensions as "
        "blx04 (difference 0.0), and `fasth3-score-bean up` now gives up on a locked host after a bounded wait "
        "instead of hanging. Cell A-fl's s7 rows were delivered earlier (line 834 of "
        "/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md); the s7 line is closed and nothing more of it was "
        "scored.\n\n"
        "Limits: temporal_flickering has no parity run against blx04's scorer, and VBench means it for static scenes, "
        "so on clips with motion it mostly reads the motion. One clip was scored three times, not every clip. %s"
        % ("\n".join(lines), read_a, read_b, scale_b, TABLE,
           "\n".join(vlines), VOICE, SETUP))
    result = {
        "status": "done",
        "outcome": "kept",
        "summary": (
            "The scoring chain on yyz2-d26u08 ended with rc 0 and every list is scored: arm A first + last's 12 clips "
            "(cases A-fl and B-fl, five dimensions, one clip three times: scorer repeatability 0.000000) and the 13 "
            "Flash first + last voice clips. Below dense on the protocol's four dimensions: %d of 12 entries in case "
            "A-fl, %d of 12 in case B-fl; both cases' rows went to ltx-rt-mac as answers to its note 5bcf94692d604a20 "
            "and are in the last section of the nvidia-schedule TABLE.md, with no verdict of ours. The voice rows are "
            "in %s and in the note `ROWS vbench flash fl voice:`. The last steps (case B-fl's rows, the voice rows, "
            "this hand-off) were done by tt-project/t1879/finish1879.py without a model run. Earlier runs: the "
            "bounded wait in `fasth3-score-bean up`, the scorer staged on yyz2-d26u08 (env: a build on blx04 from "
            "FastH3's pinned list; CPU only, nice 19, at most 8 threads; the lock was not waited on, update of 03:25 "
            "PST; the cpu-only entry until 12-21 and ledger entry 10343's end are this task's pick), parity 0.0, and "
            "cell A-fl's six clips. Files outside the worktree that this task wrote: /home/smarton/fasth3/data/t1879/, "
            "tt-project/t1879/ in the project root (committed with tp-commit), one section at the end of the "
            "nvidia-schedule TABLE.md and the table at line 834 of CELLS-base.md." % (na, nb, VOICE)),
        "message": message,
        "cells": ["score-bean-timeout", "d26u08-parity", "vbench-A-fl"],
        "no_push": "harness change in the harness repo, measure and notes only; nothing on ltx-rt",
        "artifacts": [TABLE, VOICE, "/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md", DATA + "/chain.log",
                      DATA + "/parity.yyz2-d26u08.json", ROOT + "/tt-project/t1879/rows1879.py",
                      ROOT + "/tt-project/t1879/finish1879.py",
                      ROOT + "/tt-project/state/harness-worktrees/t1879/NOTES.md"],
        "metrics": {"scoring_host": "yyz2-d26u08", "parity_diff_fast_dimensions": 0.0,
                    "scorer_repeatability_max_minus_min": 0.0,
                    "A_fl_entries_below_dense_of_12": na, "B_fl_entries_below_dense_of_12": nb,
                    "clips_scored": "6 (cell A-fl, s7) + 12 (arm A first + last) + 13 (Flash voice)"},
        "tried": [
            {"title": "time limit per host in fasth3-score-bean up", "outcome": "kept",
             "result": "rc 75 in 10 s on a locked host (hung past 50 s before)"},
            {"title": "scorer staged on yyz2-d26u08, parity clip", "outcome": "kept",
             "result": "difference 0.0 to blx04 on the three fast dimensions"},
            {"title": "runner's CPU rule: a pinned nice-19 job of another project shares its CPUs", "outcome": "kept",
             "result": "85e58478; the chain then scored every list (rc 0)"},
            {"title": "temporal_flickering as a list of its own", "outcome": "kept",
             "result": "14 clips in 84 s; no parity run against blx04 for this dimension"},
            {"title": "scorer repeatability on identical bytes, three scorings", "outcome": "kept",
             "result": "max minus min 0.000000 on five dimensions"}],
        "context_gaps": ["ltx-rt-mac's protocol names temporal flicker; FastH3's lists never scored VBench's "
                         "temporal_flickering and no parity with blx04 exists for it. It was scored through the same "
                         "scorer; VBench means it for static scenes, so on clips with motion it mostly reads the "
                         "motion."],
        "followups": [{
            "title": "upstream: the check spill's CPU wrapper pins every spill to CPUs 48-63 on a shared box",
            "spec": "On yyz2-d26u08 `/home/smarton/.tt-project/cpu-spill-wrap.sh` pins each check spill of project "
                    "ttproject to CPUs 48-63 at nice 19, whatever else is pinned on the box. At 08:33 PST 12-14 that "
                    "range, beside two FastH3 renders pinned elsewhere, left FastH3's scoring runner (which kept off "
                    "every pinned process's CPUs) with no CPU: its chain ended with rc 75 on four lists. FastH3's "
                    "side is fixed (harness commit 85e58478: a pinned nice-19 job of another project shares). Open on "
                    "the tt-project side: the wrapper could pick CPUs no other pinned job of the account holds, or "
                    "say in a file which CPUs a spill holds, so other projects' CPU jobs on the box can plan around "
                    "it. Evidence: /home/smarton/fasth3/data/t1879/chain.log (the FAILED line of 08:33 PST) and "
                    "NOTES.md of task 1879."}],
    }
    if DRY:
        print("--- message (%d characters)\n%s\n--- summary\n%s" % (len(message), message, result["summary"]))
        return
    out = os.environ.get("TTP_RESULT")
    if not out:
        fail("TTP_RESULT is not set: the notes and rows are sent, the hand-off is still to write")
    with open(out + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out + ".tmp", out)
    print("task 1879 finish: case B-fl and the voice rows are sent, the hand-off is written")


if __name__ == "__main__":
    main()
