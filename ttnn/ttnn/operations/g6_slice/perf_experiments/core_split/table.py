"""table.py <cfg>...: per-id ns of each domain-sweep config (results/dom_<cfg>_<chunk>_<side>.json) + geomeans."""
import json, math, sys, os

H = os.path.dirname(os.path.abspath(__file__))
ROWS = "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/generated/meta/g6_slice/analysis/rows.json"


def load(cfg):
    side = "stock" if cfg == "stock" else "new"
    out = {}
    for c in ("D1", "D2", "G"):
        p = f"{H}/results/dom_{cfg}_{c}_{side}.json"
        if os.path.exists(p):
            for k, v in json.load(open(p)).items():
                out[int(k)] = (v[0], v[1], v[2], c)
    return out


def main():
    cfgs = sys.argv[1:]
    data = {c: load(c) for c in cfgs}
    rows = {x["idx"]: x for x in json.load(open(ROWS))}
    ids = list(data[cfgs[0]].keys())
    print("id chunk reg pages mem dt | " + " ".join(f"{c:>12}" for c in cfgs))
    logs = {c: {"D": [], "G": []} for c in cfgs}
    for i in ids:
        r = rows[i]
        line = f"{i:5d} {data[cfgs[0]][i][3]:2} {r['reg'][:4]} {r['pages']:5d} {r['mem'][-4:]} {r['dtype'][:4]} |"
        base = data[cfgs[1] if len(cfgs) > 1 else cfgs[0]].get(i, (None,))[0]
        for c in cfgs:
            v = data[c].get(i)
            if not v or not v[0]:
                line += f" {'-':>12}"
                continue
            line += f" {v[0]:7.0f}/{v[1] or '?':>3}{'' if v[2] else '!'}"
            if base:
                logs[c]["G" if v[3] == "G" else "D"].append(math.log(v[0] / base))
        print(line)
    for grp in ("D", "G"):
        print(
            f"geomean vs {cfgs[1] if len(cfgs) > 1 else cfgs[0]} [{grp}]: "
            + " ".join(f"{c}={math.exp(sum(l[grp]) / len(l[grp])):.3f}" for c, l in logs.items() if l[grp])
        )


if __name__ == "__main__":
    main()
