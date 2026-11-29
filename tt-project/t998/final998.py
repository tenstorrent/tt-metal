"""t998: the on_pass_cmd of the wait on chain998b, the late 10 s device check of the landed commit (73929e4fc67).

  python3 final998.py
Safe to run twice. Exit 0: the chain's job ended 0 and every 10 s clip logged 'low-res first stage: 2 of 8 forwards';
the chain's tracked record files are committed (tp-commit) and the done hand-off (final998.json with the job's
numbers filled in) is in $TTP_RESULT. Exit 1, which wakes the task: anything else; it prints the chain's result lines, the job log's first
error line and its last 20 lines.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t998/out")
LINE = "low-res first stage: 2 of 8 forwards"


def wake(why):
    print(f"final998: {why}")
    for name in ("chain998.results", "chain998.safety_stop"):
        if (D / name).exists():
            print(f"-- {name}:\n{(D / name).read_text().strip()}")
    log = OUT / "batch-land10" / "run.log"
    if log.exists():
        lines = log.read_text(errors="replace").splitlines()
        first = next((l for l in lines if re.search(r"error|Error|FAILED|Traceback|refus|\[t998\]", l)), "none")
        print(f"-- {log}: first error line: {first[:300]}\n-- last 20 lines:")
        print("\n".join(l[:300] for l in lines[-20:]))
    sys.exit(1)


done = D / "chain998.done"
if not done.exists():
    wake("no chain998.done: the chain did not end (killed or rebooted?)")
if done.read_text().strip() != "0":
    wake(f"chain998.done says {done.read_text().strip()}: the 10 s job did not end 0")
results = OUT / "hf-t2v-10s-8" / "results.jsonl"
if not results.exists():
    wake(f"no {results}")
rows = [json.loads(line) for line in results.read_text().splitlines()]
timed = [row["wall_s"] for row in rows if row["kind"] == "timed"]
lowres = sorted({line.split(" - ")[-1] for row in rows for line in row["log"] if "low-res" in line})
if not timed or not all(any(LINE in line for line in row["log"]) for row in rows):
    wake(f"10 s clips: {len(timed)} timed, low-res lines {lowres}: not '{LINE}' on every clip")
if not os.environ.get("TTP_RESULT"):
    wake("TTP_RESULT is not set: nowhere to write the hand-off")
fill = {
    "@JOB10@": str(rows[0]["job"]),
    "@T10@": " and ".join(f"{t:.2f}" for t in timed),
    "@LINE10@": lowres[0] if len(lowres) == 1 else "; ".join(lowres),
    "@FLAGS10@": rows[-1]["sol_flags"],
}
record = ["tt-project/t998/chain998.state", "tt-project/t998/chain998.log"]
root = D.parent.parent
if subprocess.run(["git", "status", "--porcelain", "--", *record], cwd=root, capture_output=True, text=True).stdout.strip():
    commit = [str(D.parent / "harness/bin/tp-commit"), "tt-project: t998 chain record of the 10 s job", *record]
    if subprocess.run(commit, cwd=root).returncode:
        wake("tp-commit of the chain's record files failed: commit them by hand, then run this again")
text = (D / "final998.json").read_text()
for key, value in fill.items():
    text = text.replace(key, json.dumps(value)[1:-1])
json.loads(text)
Path(os.environ["TTP_RESULT"]).write_text(text)
print(f"final998: pass: job {fill['@JOB10@']}, timed 10 s clips {fill['@T10@']} s, '{fill['@LINE10@']}'")
