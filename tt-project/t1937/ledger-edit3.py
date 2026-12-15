#!/usr/bin/env python3
# task 1937: full texts (at most 300 characters) for the last four ledger entries that name files task 1937
# removed on yyz2-c21u08. usage: ledger-edit3.py [--go]
import subprocess, sys
go = "--go" in sys.argv
L = "/mnt/raid/smarton/fasth3-c21u08"
NEW = {
 "8507": "task 1573: tree-0d5718737a0f, tasks/t1573-*.env, out/flash*-f1* and jobs/t1573-* under " + L + " (the lane's own folder; clips of the arms of order o569). Task 1937 removed 12-15: 64 files (1.3 G) of out/flash*-f1*, each equal in sha256 on the project host",
 "9949": "FastH3 task 1758: folder " + L + "/t1758: the VBench scorer of tt-metal PR 68772 at c75cccda0748, used by fasth3-score-device. Task 1937 removed its 3.0 G kernel cache 12-15 (the next device job makes it again); its build was removed and put back the same day by box1758.sh asm",
 "10678": "task 1917: CPU run of the authors' code (row R3, transformer bf16, lxr-fl 243 frames) in " + L + "/cpu1917; reads the lane's weights, writes only its own folder. Task 1937 removed 12-15: 253 files (2.0 G) there, each equal in sha256 on the project host; 3.3 G stay",
 "10727": "task 1917: " + L + "/cpu1917/in/flash-voice.wav, bin/ref1917v.py and run folder text-flash-voice-bf16 there (text encoder in bfloat16 on the Flash voice prompt). Task 1937 removed 12-15: embeds.pt and text-state.pt of that run folder, sha256 equal on the project host",
}
for i, t in NEW.items():
    assert len(t) <= 300, (i, len(t))
    print(i, len(t), t)
    if go:
        r = subprocess.run(["ttp", "machines", "change", "edit", i, "--what", t], capture_output=True, text=True)
        print("  rc", r.returncode, (r.stdout + r.stderr).strip()[:160])
