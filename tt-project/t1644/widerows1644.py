"""Task #1644: the nine-seed look at Flash 10 s 768x1344 first + last, rung on (77824) against off (82688).
usage: widerows1644.py <QUICK.txt of the wide read> <looks.json>
looks.json: {"45": {"on": true, "off": false}, ...}: true where the stills sheet shows another background than the start
(read by eye). Counts by RULE-fl10-768x1344-wide.txt: repaint = kept_min < 0.40 AND the sheet shows another background.
Prints the per-seed table, the two counts and the verdict. Read-only."""
import json, sys

BOX = {s: "yyz2-c21u08" for s in ("44", "42", "43")}
rows, has_load = {}, False
for ln in open(sys.argv[1]):
    t = ln.split()
    if ln.startswith("seed arm"):
        has_load = "load1" in t
    if len(t) < 8 or not t[0].startswith("s") or t[1] not in ("on", "off"):
        continue
    rows.setdefault(t[0][1:], {})[t[1]] = {"rung": t[2], "valid": t[3] == "True", "kept_min": t[6], "call_s": t[7],
                                           "load1": t[8] if has_load else "n/a"}
looks = json.load(open(sys.argv[2]))
n = {"on": 0, "off": 0}; left_out = []; out = []
out.append(f"{'seed':4} {'box':12} {'arm':3} {'rung':>6} {'kept_min':>8} {'sheet: other background':>23} {'repaint':>7} {'call_s':>7} {'load1':>6}")
for seed in ("44", "42", "43", "45", "46", "47", "48", "49", "50"):
    r = rows.get(seed, {})
    ok = all(a in r and r[a]["valid"] for a in ("on", "off"))
    if not ok:
        left_out.append(seed)
    for arm in ("off", "on"):
        if arm not in r:
            out.append(f"s{seed:3} {BOX.get(seed, 'yyz2-d30u08'):12} {arm:3} no clip"); continue
        x = r[arm]
        try:
            low = float(x["kept_min"]) < 0.40
        except ValueError:
            low = None
        look = looks.get(seed, {}).get(arm)
        rep = bool(low and look) if ok and low is not None and look is not None else None
        if rep:
            n[arm] += 1
        out.append(f"s{seed:3} {BOX.get(seed, 'yyz2-d30u08'):12} {arm:3} {x['rung']:>6} {x['kept_min']:>8} "
                   f"{('yes' if look else 'no') if look is not None else 'not read':>23} "
                   f"{('yes' if rep else 'no') if rep is not None else 'left out':>7} {x['call_s']:>7} {x['load1']:>6}")
counted = 9 - len(left_out)
queue = n["on"] >= 3 and n["on"] - n["off"] >= 2
out.append(f"counts over {counted} valid seeds: rung on repaints on {n['on']}, rung off repaints on {n['off']}"
           + (f"; left out (not valid): {', '.join('s' + s for s in left_out)}" if left_out else ""))
out.append("verdict by the rule (on >= 3 seeds and >= 2 more than off): "
           + ("the canvas key is to be queued (the coordinator decides; this task queues nothing)" if queue
              else "the rung stays at 10 s 768x1344"))
print("\n".join(out))
