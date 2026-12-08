#!/bin/bash
# final-d30u08.sh: the model-free end of task 1446 (on_pass_cmd), run by the daemon from the project root once
# probe-d30u08.sh passes. It runs clean-d30u08.sh (removes our idle folder on yyz2-d30u08, closes change entry 7905,
# tells Quad) and, only when that exits 0, writes the task's done hand-off to $TTP_RESULT from the template
# final-d30u08.json beside it. Anything else: the reason and exit 3, which wakes a run. Safe to run twice: the
# clean-up keeps its own marker (/home/smarton/fasth3/data/t1446/clean-d30u08.done).
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1446; TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1446
cd "$R" || exit 3
[ -n "$TTP_RESULT" ] || { echo "final-d30u08: no TTP_RESULT"; exit 4; }
case "$(cd "$(dirname "$TTP_RESULT")" 2> /dev/null && pwd -P)" in
  "$R/tt-project/state/runs/"*) ;;
  *) echo "final-d30u08: $TTP_RESULT is outside the project's run folders"; exit 4 ;;
esac
[ -r "$T/final-d30u08.json" ] || { echo "final-d30u08: no template $T/final-d30u08.json"; exit 4; }
"$T/clean-d30u08.sh"; rc=$?
if [ "$rc" != 0 ] || [ ! -s "$D/clean-d30u08.done" ]; then
  echo "final-d30u08: the clean-up on yyz2-d30u08 is not done (rc $rc); probe state: $(head -c 300 "$D/probe-d30u08.state" 2> /dev/null)"
  exit 3
fi
if [ ! -e "$D/final-d30u08.noted" ]; then
  "$TTP" obligation progress o569 "task 1446: nothing of it is left on a Beanfield box: $(head -c 260 "$D/clean-d30u08.done" | tr '\n' ' ')" > /dev/null 2>&1 || true
  : > "$D/final-d30u08.noted"
fi
python3 -I - "$TTP_RESULT" "$T/final-d30u08.json" "$D/clean-d30u08.done" << 'PY'
import json, os, re, sys
from datetime import datetime

res, tpl, done = sys.argv[1:4]
r = json.load(open(tpl, encoding="utf-8"))
line = " ".join(open(done, encoding="utf-8", errors="replace").read().split())[:400]
m = re.match(r"(\d\d:\d\d [A-Z]{2,4} \d\d-\d\d): ", line)
when = m.group(1) if m else "the time in " + done
try:  # the marker's stamp is Pacific time; the user reads the project's home zone (America/Toronto)
    from zoneinfo import ZoneInfo

    home = datetime.fromtimestamp(os.path.getmtime(done), ZoneInfo("America/Toronto")).strftime("%H:%M %Z %m-%d")
    if m and re.fullmatch(r"\d\d:\d\d E[SD]T \d\d-\d\d", home):
        line = home + line[len(m.group(1)):]
        when = home
except Exception:
    pass
box = (
    f"- yyz2-d30u08: our idle folder there was removed at {when}, once the box answered again, Quad's row for it "
    "was free and no tray soak ran on it. The ledger entry is closed and Quad is told. Nothing of this task is left "
    "on a Beanfield box."
)
r["message"] = r["message"].replace("{BOX_LINE}", box)
r["summary"] = r["summary"].replace("{DONE_LINE}", line if line.endswith(".") else line + ".")
if "{BOX_LINE}" in r["message"] or "{DONE_LINE}" in r["summary"] or r.get("status") != "done":
    sys.exit("final-d30u08: the template did not fill")
tmp = res + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(r, f, indent=1, ensure_ascii=False)
os.replace(tmp, res)
print("final-d30u08: done hand-off written to", res)
PY
