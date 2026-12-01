#!/bin/bash
# t1081: the step left after the last wait (the hand-off's on_pass_cmd; model-free, safe to run twice). Judges once more, so
# TABLE.txt holds the lofi VBench rows that came in, checks that the four verdict lines still read as reported, fills the two
# lofi VBench lines into the prepared hand-off (final1081.json, message final1081.msg.txt) and writes it to $TTP_RESULT.
# Exit 0 with a done hand-off; 1 (the task wakes) if a verdict line changed or the table is missing.
# FINISH1081_DRY=1: no note is posted (a test).
D=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/data/t1081
V=/home/smarton/fasth3/private/streaming/vae-cuts
cd /home/smarton/fasth3/tt-metal || exit 1
: "${TTP_RESULT:?finish1081: TTP_RESULT is not set}"
$D/harness/bin/fasth3-cpu python_env/bin/python -I $D/t1081/score1081.py judge > $R/judge.out 2>&1 ||
  echo "finish1081: judge ended with $? (the table of the last good judge stands)"
python3 -I - "$D/t1081/final1081.json" "$D/t1081/final1081.msg.txt" "$V/TABLE.txt" "$TTP_RESULT" "$R/final.note" <<'EOF' || exit 1
import json, os, re, sys, time
tpl, msg, table, out, note = sys.argv[1:6]
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
res = json.load(open(tpl))
res["message"] = open(msg).read().strip()
lines = open(table).read().splitlines()
want = {"overlap32-10s-20seeds": "PASS on 20 of 20 pairs", "overlap32-4s-20seeds": "PASS on 20 of 20 pairs",
        "lofi-10s": "MISS on 4 of 4 pairs", "lofi-4s": "MISS on 4 of 4 pairs"}
vb = {}
for cell, call in want.items():
    at = [i for i, l in enumerate(lines) if l.startswith(f"cell {cell}:")]
    if len(at) != 1 or call not in lines[at[0]] or "interim" in lines[at[0]]:
        print(f"finish1081: the line of cell {cell} no longer reads '{call}': {lines[at[0]][:300] if at else 'missing'}")
        sys.exit(1)
    rows = []
    for l in lines[at[0] + 1:]:
        if l.startswith("cell "):
            break
        if l.strip().startswith("5 VBench "):
            rows.append(l.strip()[len("5 VBench "):])
    if rows and "not yet measured: 5 VBench" not in lines[at[0]]:
        vb[cell] = "; ".join(rows) + " (4 of 4 pairs)."
    else:
        n = re.findall(r"\((\d) of 4 pairs scored\)", lines[at[0]])
        vb[cell] = (f"scored on {min(n) if n else '?'} of 4 pairs when the hand-off was due, so no figure is given; "
                    "the miss on shimmer stands whatever VBench says.")
def fill(x):
    if isinstance(x, str):
        return x.replace("@LOFI10@", vb["lofi-10s"]).replace("@LOFI4@", vb["lofi-4s"])
    if isinstance(x, dict):
        return {k: fill(v) for k, v in x.items()}
    if isinstance(x, list):
        return [fill(v) for v in x]
    return x
res = fill(res)
assert "@LOFI" not in json.dumps(res)
tmp = out + ".tmp"
with open(tmp, "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
os.replace(tmp, out)
with open(note, "w") as f:
    f.write(f"result: t1081 final table judged {time.strftime('%H:%M')} PST: verdicts as reported (overlap 32 PASS on 20 of 20 "
            f"pairs at 10 s and at 4 s, proposal with the open condition of the user's look; lofi MISS at both lengths). "
            f"lofi VBench at 10 s: {vb['lofi-10s']} At 4 s: {vb['lofi-4s']} "
            f"Table: {table}; pairs: {os.path.dirname(table)}/pairs/.")
print("finish1081: hand-off written to", out)
EOF
if [ -z "$FINISH1081_DRY" ] && [ ! -e $R/final.sent ]; then
  $D/harness/bin/ttp note "$(cat $R/final.note)" > /dev/null 2>&1 && date > $R/final.sent
fi
[ -n "$FINISH1081_DRY" ] || rm -rf $R/tmp
exit 0
