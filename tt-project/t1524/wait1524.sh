#!/bin/bash
# t1524 wait probe (read-only): exit 0 once the host decode's three deciding units have their rows (y:lxr-fl,
# hold:lxr-fl, y:lx-fl) or the detached job host1524 has ended, whatever its outcome; 1 while it runs.
R=/home/smarton/fasth3/tt-metal
F=/home/smarton/fasth3/data/t1524/host/host1524.txt
if grep -q "^(y) lx-fl frame 0" "$F" 2>/dev/null; then echo "t1524: the host decode rows are there"; exit 0; fi
"$R/tt-project/harness/bin/ttp" detach --check "$R/tt-project/state/runs/5792/host1524.rc" >/dev/null 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo "t1524: the host decode job has ended"; exit 0; fi
if [ $rc -eq 1 ]; then echo "t1524: waiting on the host decode (host1524)"; exit 1; fi
echo "t1524: the detach check of host1524 gave rc $rc"; exit $rc
