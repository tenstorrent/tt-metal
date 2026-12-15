#!/usr/bin/env python3
# task 1937, step E (15:18 PST 12-15): full texts (at most 300 characters) for the ledger entries that name
# what step E removed on yyz2-c21u08. Entry 10112 (folder fasth3-t1735, now gone) is ended, its undo not run.
# usage: ledger-edit4.py [--go]
import subprocess, sys
go = "--go" in sys.argv
L = "/mnt/raid/smarton/fasth3-c21u08"
NEW = {
 "9936": "task 1757 (order 5233, LightX2V adapter v1.2 against v1.3): folder t1757 in " + L + " (tree-3dba04a274bc, scripts, clips, frames of t1757v13-served, t1757v12-served, t1757v12cold-served). Task 1937 removed the v1.2 adapter file 12-15 (sha256 equal on the project host; on HF)",
 "10678": "task 1917: CPU run of the authors' code (row R3, transformer bf16, lxr-fl 243 frames) in " + L + "/cpu1917; writes only its own folder. Task 1937 removed 12-15: 253 files (2.0 G), sha256 equal on the project host, dl-lx's file too (weights-lxr.safetensors dangles); 3.3 G stay",
}
CLOSE = {
 "10112": "task 1937 removed /mnt/raid/smarton/fasth3-t1735 at 15:18 PST 12-15 on the disk order of message 6345 (its 59 small files copied to the project host first, sha256 equal; the measure's original is on yyz2-c31u02); undo not run",
}
for i, t in NEW.items():
    assert len(t) <= 300, (i, len(t))
    print(i, len(t), t)
    if go:
        r = subprocess.run(["ttp", "machines", "change", "edit", i, "--what", t], capture_output=True, text=True)
        print("  rc", r.returncode, (r.stdout + r.stderr).strip()[:160])
for i, w in CLOSE.items():
    print("close", i, w)
    if go:
        r = subprocess.run(["ttp", "machines", "change", "close", i, "--why", w], capture_output=True, text=True)
        print("  rc", r.returncode, (r.stdout + r.stderr).strip()[:160])
