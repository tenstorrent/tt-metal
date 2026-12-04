"""median.py CSV : median/min/max DEVICE KERNEL DURATION (launches 2..N) of the ops report, by header name."""
import subprocess, sys

out = subprocess.run(
    [
        sys.executable,
        "/localdev/pmilojevic/campaign/bh-lb-18/slots/chip1/.claude/skills/tooling/scripts/ops_csv.py",
        "summary",
        sys.argv[1],
        "--skip-first",
        "1",
    ],
    capture_output=True,
    text=True,
).stdout
lines = [l for l in out.splitlines() if l.strip() and not l.startswith("#")]
head = lines[0].split()
for line in lines[1:]:
    f = line.split()
    if f[0].isdigit() and int(f[0]) >= 10:
        # columns before "median": launches dev cores sum_ns; a device-only report leaves cores blank
        i = head.index("median")
        if "device-only" in out:
            i -= 1
        print(f"launches={f[0]} median={f[i]} min={f[i+1]} max={f[i+2]}")
