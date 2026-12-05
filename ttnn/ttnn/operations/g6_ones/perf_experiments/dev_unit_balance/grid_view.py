import subprocess, sys, re

csv, risc, zone = sys.argv[1], sys.argv[2], sys.argv[3]
out = subprocess.run(
    [
        sys.executable,
        "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3/.claude/skills/tooling/scripts/zone_table.py",
        "--programs",
        "6",
        "--lanes",
        "--zone",
        zone,
        csv,
    ],
    capture_output=True,
    text=True,
).stdout
vx = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16]
g = {}
for line in out.splitlines():
    m = re.match(r"\s+(\d+),(\d+)\s+(BRISC|NCRISC)\s+\S+\s+zone\s+\d+\s+([\d,]+)", line)
    if m and m[3] == risc:
        g[(vx.index(int(m[1])), int(m[2]) - 2)] = int(m[4].replace(",", ""))
for y in range(10):
    print(" ".join(f"{g.get((x, y), 0):5d}" for x in range(11)))
