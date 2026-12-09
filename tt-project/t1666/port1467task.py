#!/usr/bin/env python3
"""Stop-path port of tt-project/t1467/flashtask1467.sh with tt-project/t1658/port1658.py's arm1526d.sh rules (the same
shape: a task script that job1467.sh runs in its `own` mode). Four of its lines differ from that script's anchors
(the log prefix, an inline environment, its own log tag, a done-file verdict): they are set to the anchors' words,
ported, and set back; the verdicts then follow job1597.sh's (a skip at the gate is a stop, exit 7, never DONE).
usage: port1467task.py <in> <out>"""
import subprocess, sys, tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
s = Path(sys.argv[1]).read_text()


def sub(s, old, new):
    if s.count(old) != 1:
        sys.exit(f"port1467task: NOT written, anchor there {s.count(old)} time(s): {old[:80]!r}")
    return s.replace(old, new)


ENV_OLD = "  T1205_JOB=$JOB T1467_BUILD=1 \\\n  $T/venv/bin/python -u -m pytest"
ENV_TMP = '  T1205_JOB=$JOB T1467_BUILD=1 @@\nenv -i "${ENVV[@]}" ${TEL[@]+"${TEL[@]}"} \\\n  $T/venv/bin/python -u -m pytest'
ENV_PORTED = '  T1205_JOB=$JOB T1467_BUILD=1 @@\nenv -i "${ENVV[@]}" T1205_STOP_FILE=$STOPF ${TEL[@]+"${TEL[@]}"} \\\n  $T/venv/bin/python -u -m pytest'
ENV_NEW = "  T1205_JOB=$JOB T1467_BUILD=1 T1205_STOP_FILE=$STOPF \\\n  $T/venv/bin/python -u -m pytest"
s = sub(s, 'say() { echo "flashtask $(TZ', 'say() { echo "arm1526d $(TZ')
s = sub(s, ENV_OLD, ENV_TMP)
s = sub(s, "grep -aE 'T1205 load|T1205 stopped|T1467 '", "grep -aE 'T1205 load|T1205 stopped|T1500 '")
s = sub(s, 'if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then', 'if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ "$bad" = 0 ]; then')
with tempfile.TemporaryDirectory(dir=here) as d:
    a, b = Path(d) / "in.sh", Path(d) / "out.sh"
    a.write_text(s)
    r = subprocess.run([sys.executable, str(here.parent / "t1658" / "port1658.py"), "1526d", str(a), str(b)], capture_output=True, text=True)
    if ": written" not in r.stdout:
        sys.exit("port1467task: NOT written: " + (r.stdout + r.stderr).replace(d, "<tmp>"))
    s = b.read_text()
s = sub(s, 'say() { echo "arm1526d $(TZ', 'say() { echo "flashtask $(TZ')
s = sub(s, ENV_PORTED, ENV_NEW)
s = sub(s, "T1205 body|T1500 '", "T1205 body|T1467 '")
s = sub(s, 'if [ $rc = 0 ] && { { [ "$passed" -ge 1 ] && [ "$bad" = 0 ]; } || [ "$skipped" -ge 1 ]; }; then',
        'if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then')
s = sub(s, 'if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then\n  say "STOPPED on time', 'if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then\n  say "STOPPED on time')
sub(s, 'say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines', "")  # port1658.py's own rule did this one
Path(sys.argv[2]).write_text(s)
print(f"port1467task: written {sys.argv[2]}")
