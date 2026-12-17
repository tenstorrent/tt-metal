#!/usr/bin/env python3
"""task 2067: model-free end of phase 2b (the wait's on_pass_cmd).

Needs `PHASE2B OK` in the driver's log. Copies the logs to the record folder, adds the phase 2 result to NOTES.md
(once) and commits it, writes the `done` hand-off to $TTP_RESULT. Safe to run twice. `--dry` prints and writes nothing.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = "/home/smarton/fasth3/tt-metal"
R = ROOT + "/tt-project/state/runs/8429"
W = ROOT + "/tt-project/state/runs/8481"
REC = "/home/smarton/fasth3/data/t2067/record"
NOTES = ROOT + "/tt-project/t2067/NOTES.md"
MARK = "## Phase 2 result"
T1556 = "[task #1556](http://127.0.0.1:18701/#task=1556)"
P1_GB, FREE0 = 321.68, "303G"
P1_CLOSED = ["#8494", "#8552", "#8857", "#9088", "#9918", "#10015", "#10136", "#10162", "#10237", "#10605"]
dry = "--dry" in sys.argv
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()


def read(p):
    try:
        return open(p, errors="replace").read()
    except OSError:
        return ""


log = read(W + "/p2b.log")
if "PHASE2B OK" not in log and not dry:
    print("finish: no PHASE2B OK in p2b.log; a model run must read it")
    sys.exit(1)
rm = read(W + "/rm-d.all.log") + read(W + "/rm-e.all.log")
removed = {m.group(1): (int(m.group(2)), int(m.group(3)))
           for m in re.finditer(r"^REMOVED (fasth3-t\d{4}) files=(\d+) bytes=(\d+) .*\brc=0", rm, re.M)}
final = read(W + "/final-e.txt") or read(W + "/final-d.txt")
avail = re.search(r"^FINAL \S+ avail=(\d+)", final, re.M)
avail_gb = int(avail.group(1)) / 1e9 if avail else float("nan")
dfline = next((l for l in final.splitlines() if l.startswith("/dev/")), "df line missing")
cols = dfline.split()
free_h, used_pct = (cols[3], cols[4]) if len(cols) > 4 else ("?", "?")
left = re.findall(r"^LEFT (\S+) (\d*)", final, re.M)
closed = re.findall(r"^CLOSED (#\d+) (fasth3-t\d{4})", log, re.M)
checks = re.findall(r"^CHECK (t\d{4}) rc=0 expect=(\d+) list=\2 bad=0", read(R + "/copy2067.log"), re.M)
p2_gb = sum(b for _, b in removed.values()) / 1e9
end = re.search(r"PHASE2B OK at (\d\d:\d\d)", log)
end_t = end.group(1) + " PST" if end else time.strftime("%H:%M %Z")
rm_txt = ", ".join(f"{k} {b / 1e9:.2f} GB ({n} files)" for k, (n, b) in sorted(removed.items()))
left_txt = ", ".join(f"{d} {int(b) / 1e9:.2f} GB" if b else d for d, b in left)
chk = {k: v for k, v in checks}
chk_txt = ", ".join(f"{k} {chk[k]}" for k in ("t1917", "t1659", "t1895", "t1631") if k in chk)

section = f"""
{MARK} (written by finish.py at {time.strftime('%H:%M %Z %m-%d')})

- The first phase 2 driver stopped at 15:02 PST and removed nothing: the copy job had not ended within its 4 h wait
  (the route box -> host gave 0.2-0.6 MB/s and cut rsync often; it resumed each time).
- Phase 2b (`tt-project/t2067/p2b.sh`, ended {end_t}): whole folders removed after their copy checks passed
  (`CHECK <id> rc=0 expect=N list=N bad=0`; files copied and checked: {chk_txt}): {rm_txt}.
  Phase 2 removed {p2_gb:.2f} GB; phase 1 and 2 together {P1_GB + p2_gb:.2f} GB.
- Ledger entries closed in phase 2: {', '.join(f'{e} ({d})' for e, d in closed)}. Never run their undo again.
- /mnt/raid at the end: `{dfline}` ({FREE0} free before the task; other accounts cleaned up in the same hours too).
- FastH3 folders on the box now: {left_txt}.
- The table's "until phase 2" and "in phase 2" cells above are settled by this section; logs are in the record folder.
"""

summary = (
    f"On yyz2-c31u02 FastH3's data of finished tasks under /mnt/raid/smarton is removed: {P1_GB + p2_gb:.1f} GB "
    f"({P1_GB} GB at 11:11 PST, {p2_gb:.2f} GB by {end_t}); /mnt/raid went from {FREE0} free at 10:46 PST to "
    f"{free_h} free ({used_pct} used; other accounts cleaned up in the same hours too). "
    "17 folders are gone whole (t1603, t1686, t1693, t1700, t1745, t1749, t1756, t1785, t1792, t1793, t1809, t1908, "
    "t2052, t1659, t1917, t1895, t1631) and the device-sample parts of t1678 (12.22 GB). "
    "Kept: fasth3-checks, fasth3-score and fasth3-t1735 (in use), and 23.8 GB in fasth3-t1678: its 118 result files "
    "(23.76 GB) have no copy on the project host and are over the 20 GB copy limit, so ledger entry #8809 stays open. "
    "No result file was lost: of 4,634 result files hashed on the box 3,800 had a host copy with the same sha256, and "
    "every other result file of a removed folder was copied to /home/smarton/fasth3/data/t<id>/from-c31u02/ and passed "
    f"sha256sum -c before its removal (phase 2: {chk_txt} files). "
    "Each removal followed the rule of message 5106 (own files only, one device, no mount inside, links to other "
    "places unlinked and never followed, no process using it; other accounts' open files cannot be read without root, "
    "so their arguments and our own processes were checked). "
    f"14 ledger entries are closed ({', '.join(P1_CLOSED + [e for e, _ in closed])}) and their undo must not run "
    f"again; {T1556} is cancelled. The per-folder table is in tt-project/t2067/NOTES.md."
)
result = {
    "status": "done",
    "summary": summary,
    "artifacts": [NOTES, ROOT + "/tt-project/t2067/p2b.sh", REC, "/home/smarton/fasth3/data/t<id>/from-c31u02/"],
    "metrics": {"removed_gb": round(P1_GB + p2_gb, 2), "removed_gb_phase2": round(p2_gb, 2),
                "free_before": FREE0, "free_after": free_h, "folders_removed_whole": 13 + len(removed),
                "ledger_entries_closed": len(P1_CLOSED) + len(closed), "result_files_lost": 0,
                "kept_on_box": left_txt},
    "outcome": "kept",
    "no_push": "clean-up and notes only, no code",
    "followups": [{
        "title": "yyz2-c31u02: decide on fasth3-t1678's 23.76 GB of results that have no copy on the project host",
        "spec": "On yyz2-c31u02, /mnt/raid/smarton/fasth3-t1678 still holds 118 result files (23.76 GB: ref 14.23, "
                "tf24 4.70, tf36 4.83 GB, the saved per-block states of the authors' CPU forward of task 1678) with no "
                "copy on the project host; task 2067 kept them because they are over its 20 GB copy limit. Either copy "
                "them to /home/smarton/fasth3/data/t1678/from-c31u02/ (the route gives about 0.3 MB/s, so about a day; "
                "check sha256 against /home/smarton/fasth3/data/t2067/record/sha-box.txt) or decide they can be "
                "rebuilt and drop them; then remove the folder by the rule of message 5106 and close ledger entry "
                "#8809. CPU only, nice 19, nothing of another account.",
    }],
}

if dry:
    print(section)
    print(json.dumps(result, indent=1))
    sys.exit(0)
if len(removed) != 4 or len(closed) != 4 or not avail:
    print(f"finish: removed {len(removed)}, closed {len(closed)}, final df {'ok' if avail else 'missing'}; a model run must read p2b.log")
    sys.exit(1)
out = os.environ.get("TTP_RESULT")
if not out:
    print("finish: TTP_RESULT is not set")
    sys.exit(1)
os.makedirs(REC + "/copy", exist_ok=True)
for p in [R + "/phase2.log", R + "/copy2067.log", ROOT + "/tt-project/t2067/p2b.sh"] + glob.glob(W + "/p2b.*") \
        + glob.glob(W + "/rm-*.log") + glob.glob(W + "/final-*.txt") + glob.glob(W + "/s?.list") + glob.glob(R + "/rm/fresh-[de].*"):
    if os.path.isfile(p):
        shutil.copy2(p, REC)
for p in glob.glob(R + "/copy/*"):
    if os.path.isfile(p):
        shutil.copy2(p, REC + "/copy")
old = read(NOTES)
if MARK not in old:
    open(NOTES, "a").write(section)
    c = subprocess.run([ROOT + "/tt-project/harness/bin/tp-commit",
                        "tt-project: t2067 phase 2 result\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
                        "tt-project/t2067/NOTES.md"], cwd=ROOT, capture_output=True, text=True)
    print("tp-commit rc", c.returncode, (c.stdout + c.stderr).strip()[-300:])
    if c.returncode != 0:  # never leave a tracked file modified in the root: put it back, keep the text in the record
        open(NOTES, "w").write(old)
        open(REC + "/phase2-result.md", "w").write(section)
        result["summary"] += " The phase 2 section of the notes could not be committed; it is in " + REC + "/phase2-result.md."
tmp = out + ".tmp"
json.dump(result, open(tmp, "w"), indent=1)
os.replace(tmp, out)
subprocess.run(["ttp", "note", f"t2067 done: {P1_GB + p2_gb:.1f} GB removed on yyz2-c31u02, {free_h} free on /mnt/raid, "
                f"14 ledger entries closed, no result file lost; fasth3-t1678's 23.8 GB kept (no host copy)"], cwd=ROOT)
print("finish: done hand-off written")
