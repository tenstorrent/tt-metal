"""ab_parse.py <log> <mesh> <arm>: 'case sparse MLA <box> <scenario> <mode>: X ms' lines -> raw csv rows"""
import re, sys

log, mesh, arm = sys.argv[1:4]
for l in open(log, errors="ignore"):
    m = re.match(r"^(\S+) sparse MLA Galaxy(?: 4x4(?: subtorus)?)? (.+?) (untraced|traced): ([0-9.]+) ms", l)
    if not m:
        continue
    case, scen, mode, ms = m.groups()
    if scen.startswith("real "):
        _, layer, length = scen.split()
        test = "real_data"
    else:
        test, layer, length = "gate", "-", scen
    print(f"{mesh},{test} {mode},{case},{layer},{length},{arm},{ms}")
