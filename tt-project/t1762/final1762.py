#!/usr/bin/env python3
"""Task 1762, last step: runs once the CPU scoring of arm T3's nine clips has ended (vb1762t3cpu.rc exists).

As the on_pass_cmd of the waiting hand-off (the daemon sets TTP_RESULT), with --send: rebuilds the rows, writes T3's
CPU VBench line where message.txt and summary.txt carry VBT3LINE, commits them, sends the note `ROWS flash T3 VBench:`
(with T2's three text clips over the background bar, message id 5404), files the receipts of o749 and o825 and writes
the done hand-off to TTP_RESULT. Anything unexpected (a row out, a line of another shape, a failed commit) exits
non-zero before a note goes out, so a model run takes it up. Without --send it prints the line and the note only.
It starts no device job, runs no arm and sends nothing to the serving project."""
import datetime, json, os, re, subprocess, sys, zoneinfo

ROOT = "/home/smarton/fasth3/tt-metal"
T = ROOT + "/tt-project/t1762"
P = "/home/smarton/fasth3/private/flash-still"
OUT = P + "/final"
RC = ROOT + "/tt-project/state/runs/7030/vb1762t3cpu.rc"
TTP = ROOT + "/tt-project/harness/bin/ttp"
KEY = "VBT3LINE"
SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging",
         "motion_smoothness": "motion"}
LONG = {"subject_consistency": "subject consistency", "background_consistency": "background consistency",
        "imaging_quality": "imaging quality", "motion_smoothness": "motion smoothness"}
SPREAD = {"subject_consistency": "0.0005", "background_consistency": "0.0008", "imaging_quality": "0.0002",
          "motion_smoothness": "0.0003"}
LINE = re.compile(
    r"^CPU \| T3 \| (text|first\+last) \| (\w+) \| stock ([\d.]+) to ([\d.]+) \| arm ([\d.]+) to ([\d.]+) \| "
    r"at or above stock's lowest: (\d+) of (\d+) \(with spread (\d+)\) \| lowest arm clip minus stock's lowest "
    r"([+-][\d.]+)(?: WITHIN 0\.002 OF THE BAR)? \| (inside|outside \(inside with the scorer's spread\)|outside) \| ")
T2BG = ("T2's three text clips over the background bar (1.10 x stock; swim of the still area, T2 on its own still area "
        "over stock's): library seed 42 1.33 x stock's 0.0123 (on stock's still area T2 reads 0.0207, 1.68 x); doorstep "
        "seed 42 1.30 x, T2 0.0043 against stock's 0.0033; doorstep seed 43 1.30 x, T2 0.0043 against stock's 0.0033. "
        "T2's other text clips read 0.66, 0.70 and 0.97 x, its first+last clips 1.02, 0.85 and 0.64 x.")


def put(path, text):
    open(path + ".tmp", "w").write(text)
    os.replace(path + ".tmp", path)


def join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def rows():
    """The eight CPU lines of T3 from rows.txt, or the reason they are not all there."""
    got = []
    for ln in open(P + "/rows/dg/rows.txt"):
        if not ln.startswith("CPU | T3 |"):
            continue
        m = LINE.match(ln)
        if not m:
            return None, "a CPU line of T3 has another shape: " + ln.strip()[:200]
        kind, dim, slo, _, alo, _, n0, n, n1, mg, word = m.groups()
        if dim not in SHORT or int(n) != (6 if kind == "text" else 3):
            return None, "a CPU line of T3 has an unexpected dimension or clip count: " + ln.strip()[:200]
        got.append({"kind": kind, "dim": dim, "stock_lo": slo, "arm_lo": alo, "n0": int(n0), "n": int(n), "n1": int(n1),
                    "margin": mg, "inside": word == "inside"})
    if len(got) != 8 or len({(r["kind"], r["dim"]) for r in got}) != 8:
        return None, "%d of 8 CPU lines of T3 are in rows.txt" % len(got)
    return got, None


def sentence(rs):
    ins, outs = [r for r in rs if r["inside"]], [r for r in rs if not r["inside"]]
    if not outs:
        return ("on CPU (the nine T3 clips, four dimensions) all 8 lines are inside stock's own seed range. T3's VBench "
                "holds; its misses stay the flicker line on 3 of 9 clips and the background on 1 of 9.")
    by = []
    for kind in ("text", "first+last"):
        ds = [SHORT[r["dim"]] for r in ins if r["kind"] == kind]
        if ds:
            by.append(kind + " " + join(ds))
    items = []
    for r in outs:
        sp = ", %d with the scorer's spread of %s" % (r["n1"], SPREAD[r["dim"]]) if r["n1"] > r["n0"] else ""
        items.append("%s %s %s against %s (%d of %d clips inside%s)" % (r["kind"], LONG[r["dim"]], r["arm_lo"],
                                                                         r["stock_lo"], r["n0"], r["n"], sp))
    head = "on CPU (the nine T3 clips) inside on %d of 8" % len(ins) + (": " + "; ".join(by) if by else "") + ". "
    return (head + "Outside on %d, lowest T3 clip against stock's lowest: " % len(outs) + "; ".join(items) + ". T3's "
            "misses are then the flicker line on 3 of 9 clips, the background on 1 of 9 and "
            + ("this VBench line." if len(outs) == 1 else "these VBench lines."))


def ttp(*args):
    q = subprocess.run([TTP, *args], cwd=ROOT, capture_output=True, text=True)
    return q.returncode, (q.stdout + q.stderr)[-1500:]


def once(name, *args):
    """A ttp call that goes out once: its marker in OUT says it went."""
    mark = OUT + "/" + name + ".sent"
    if os.path.exists(mark):
        return True
    rc, out = ttp(*args)
    put(OUT + "/" + name + ".out", "rc=%d\n%s\n" % (rc, out))
    if rc == 0:
        put(mark, args[-1] + "\n")
    print(name, "rc", rc)
    return rc == 0


def main():
    send, dest = "--send" in sys.argv, os.environ.get("TTP_RESULT")
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(RC):
        print("the CPU scoring of T3's clips has not ended (no " + RC + ")")
        return 1
    q = subprocess.run(["tt-project/t1762/section1762g.sh"], cwd=ROOT, capture_output=True, text=True)
    if q.returncode:
        print("section1762g.sh failed, rc %d: %s" % (q.returncode, (q.stdout + q.stderr)[-800:]))
        return 2
    rs, why = rows()
    if rs is None:
        print(why + " (scoring job rc " + open(RC).read().strip() + ", log tt-project/state/runs/7030/vb1762t3cpu.log)")
        return 3
    s = sentence(rs)
    n_in = sum(1 for r in rs if r["inside"])
    note = ("ROWS flash T3 VBench: arm T3 (sparse on forwards 2-3), nine clips against stock's own seed range, " + s +
            " The verdict by rule block 6 stays neither; by message id 5404 T2 goes to the proof and T3 is the fallback. "
            + T2BG + " Rows: " + P + "/rows/dg/rows.txt (sections 4 and 5) and " + P + "/TABLE.md.")
    put(OUT + "/t3-vbench-line.txt", s + "\n")
    put(OUT + "/t3-note.txt", note + "\n")
    print(s)
    print(note)
    if not send:
        return 0

    # the tracked files: fill the line, add the metric and the closing notes, commit; a failed commit puts them back
    names = ("message.txt", "summary.txt", "metrics.json", "NOTES.md")
    old = {n: open(T + "/" + n).read() for n in names}
    new = dict(old)
    for n in ("message.txt", "summary.txt"):
        if KEY in old[n]:
            new[n] = old[n].replace(KEY, s)
        elif s not in old[n]:
            print(n + " has neither the placeholder nor this line")
            return 4
    m = json.loads(old["metrics.json"])
    m["t3_vbench_cpu_lines_inside"] = "%d of 8" % n_in
    new["metrics.json"] = json.dumps(m, indent=1) + "\n"
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST")
    if "## Last step (final1762.py)" not in old["NOTES.md"]:
        new["NOTES.md"] = old["NOTES.md"].rstrip("\n") + (
            "\n\n## Last step (final1762.py), " + now + " 12-13\n\n"
            "- The CPU scoring of T3's nine clips ended (rc " + open(RC).read().strip() + "); rows rebuilt.\n"
            "- T3 VBench: " + s + "\n"
            "- Line written into message.txt and summary.txt; note `ROWS flash T3 VBench:` with T2's three background "
            "misses; receipts of o749 and o825; done hand-off. Nothing is left for this task.\n"
            "- The clips, hash lists, inputs and driver stay in place for the key task's proof (clean1762.sh not run).\n")
    changed = [n for n in names if new[n] != old[n]]
    if changed:
        for n in changed:
            put(T + "/" + n, new[n])
        q = subprocess.run(["tt-project/harness/bin/tp-commit", "tt-project: t1762 T3 CPU VBench line, last notes",
                            *["tt-project/t1762/" + n for n in changed]], cwd=ROOT, capture_output=True, text=True)
        put(OUT + "/commit.out", "rc=%d\n%s\n" % (q.returncode, (q.stdout + q.stderr)[-2000:]))
        if q.returncode:
            for n in changed:
                put(T + "/" + n, old[n])
            print("tp-commit failed, rc %d; the files are put back: %s" % (q.returncode, (q.stdout + q.stderr)[-600:]))
            return 5

    sent = once("t3-note", "note", note)
    rec = [once("o749", "obligation", "receipt", "o749",
                "Task 1762 answered message 5289: what runs next toward 8.0 s is arm T2 (sparse on forwards 2-4: text "
                "11.43-11.78 s, first+last 12.77-12.84 s, 2.00-2.40 s saved), sent on to the one-box proof by message id "
                "5404, with T3 as the fallback; no ex4 prompt was used for the rows. Chat answer with the done hand-off; "
                "rows " + P + "/TABLE.md and rows/dg/rows.txt; notes ROWS flash T3 and ROWS flash T3 VBench."),
           once("o825", "obligation", "receipt", "o825",
                "Task 1762 read T2 and T3 with stock from the same noise (job t1762dg1-185436 on yyz2-c21u08, 476 s, 29 "
                "clips): seconds, flicker with Console beside, background, brightness, frames and VBench on CPU (T2 inside "
                "on 5 of 8 lines, T3 inside on %d of 8); verdict by rule block 6 neither, dated line for message id 5404 "
                "under it. Rows " % n_in + P + "/rows/dg/rows.txt; notes ROWS flash T3, PATHS flash arms, ROWS flash T3 "
                "VBench; chat answer with the done hand-off.")]

    q = subprocess.run([sys.executable, "-I", T + "/result1762.py", OUT, "done"], cwd=ROOT, capture_output=True, text=True)
    if q.returncode:
        print("result1762.py failed, rc %d: %s" % (q.returncode, (q.stdout + q.stderr)[-600:]))
        return 6
    r = json.load(open(OUT + "/result.json"))
    r["summary"] += (" The T3 VBench rows went out as the `ROWS flash T3 VBench:` note." if sent else
                     " The `ROWS flash T3 VBench:` note was not sent from the wait step: its text is in " + OUT +
                     "/t3-note.txt and its line is in the message.")
    if not all(rec):
        r["summary"] += " A receipt of o749 or o825 was not recorded from the wait step (" + OUT + "/o749.out, o825.out)."
    text = json.dumps(r, indent=1)
    put(OUT + "/result-final.json", text)
    if dest:
        put(dest, text)
    print("done hand-off written" + (" to TTP_RESULT" if dest else " (no TTP_RESULT: " + OUT + "/result-final.json only)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
