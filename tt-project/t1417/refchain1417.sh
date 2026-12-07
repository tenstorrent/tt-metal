#!/bin/bash
# Chain of pieces for one 4 s CPU reference clip (task 1417; from t1412/refchain1412.sh). Each forward is kept on
# disk, so a stop or reboot resumes at the next forward. The projected end is written after every forward; there is
# no 20-hour stop (order of msg 3556).
# env: REF1417_SEED, REF1417_OUT, REF1417_UNET, REF1417_PY, REF1417_EXTRA as ref1417.sh; REF1417_KEY names the progress
#      reports; REF1417_N1, REF1417_N2: forwards of pass 1 and pass 2 (8 and 3; 0 and 4 for the one-pass served recipe).
# exit: 0 the clip is whole, 75 stopped for memory, else the piece's code after two failures.
set -u
R=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1417
SEED=${REF1417_SEED:-44}
OUT=${REF1417_OUT:-$T/ref/ex4-s$SEED-f107-card-olderos}
KEY=${REF1417_KEY:-$(basename "$OUT")}
export REF1417_SEED=$SEED REF1417_OUT=$OUT
mkdir -p "$OUT"
[ -s "$OUT/chain-start" ] || date +%s > "$OUT/chain-start"
n=0; bad=0; lowmem=0
project() {  # what is left at the kept forwards' pace; prints one line and writes projection.txt
  "$R/python_env/bin/python" -I - "$OUT" "${REF1417_N1:-8}" "${REF1417_N2:-3}" <<'PY'
import glob, json, sys, time
out, n1, n2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sec = {t: [json.load(open(f))["seconds"] for f in sorted(glob.glob(f"{out}/{t}-fwd-*.json"))] for t in ("p1", "p2")}
p1, p2 = sec["p1"], sec["p2"]
if not p1 and not p2:
    print("no forward yet"); sys.exit(0)
f = lambda n: 64.2 * n + 0.381 * n * n  # s per forward at 4 threads against thousands of tokens, fitted to task 1412
tok1, tok2 = 32 * 26 * 46 / 1000, 32 * 48 * 84 / 1000
per2 = sum(p2) / len(p2) if p2 else sum(p1) / len(p1) * f(tok2) / f(tok1)
per1 = sum(p1) / len(p1) if p1 else per2 * f(tok1) / f(tok2)
pace = per1 / f(tok1)
decode = 107 / 39 * 3146 * min(1.5, max(0.5, pace)) + 600
left = (n1 - len(p1)) * per1 + (n2 - len(p2)) * per2 + decode
end = time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() + left - 8 * 3600))
line = (f"p1 {len(p1)}/{n1} at {per1:.0f} s, " if n1 else "") + f"p2 {len(p2)}/{n2} at {per2:.0f} s{'' if p2 else ' (estimate)'}, decode {decode:.0f} s (estimate), left {left / 3600:.1f} h, projected end {end}"
open(f"{out}/projection.txt", "w").write(line + "\n")
print(line)
PY
}
while :; do
  while [ -e "$T/cpu.want" ]; do sleep 15; done
  n=$((n + 1))
  need=150  # measured peaks: 96.4 GB in the text stage, 112.9 GB at the model load (run.log of ex4-s44-f107-card-olderos)
  t0=$(date +%s)
  REF1417_NEED_GB=$need "$R/tt-project/t1417/ref1417.sh" --max-forwards 1 >> "$OUT/run.log" 2>&1 &
  pid=$!
  stopped=0
  while kill -0 "$pid" 2>/dev/null; do
    avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt 60 ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q -e ref1417 -e ref1412; then
      kill -TERM "$pid"; stopped=1
      echo "$(date -u +%FT%TZ) piece $n stopped: $avail GB available" >> "$OUT/pieces.log"
      break
    fi
    sleep 20
  done
  wait "$pid"; rc=$?
  echo "$(date -u +%FT%TZ) piece $n rc $rc in $(( $(date +%s) - t0 )) s" >> "$OUT/pieces.log"
  if [ "$stopped" = 1 ]; then echo "refchain1417: stopped for memory"; exit 75; fi
  case $rc in
    0) echo "refchain1417: clip whole after $n pieces"
       "$R/tt-project/harness/bin/ttp" progress report result --key "$KEY-whole" "$KEY: clip whole, frames in $OUT/frames" > /dev/null 2>&1
       exit 0 ;;
    7) bad=0; lowmem=0
       proj=$(project); echo "$(date -u +%FT%TZ) projection: $proj" >> "$OUT/pieces.log"
       k=$(ls "$OUT" | grep -c -E '^p[12]-fwd-[0-9]+\.json$')
       "$R/tt-project/harness/bin/ttp" progress report result --key "$KEY-fwd-$k" "$KEY: $proj" > /dev/null 2>&1 ;;
    75) lowmem=$((lowmem + 1)); if [ "$lowmem" -gt 72 ]; then echo "refchain1417: no memory for 6 h"; exit 75; fi; sleep 300 ;;
    *) bad=$((bad + 1)); if [ "$bad" -ge 2 ]; then echo "refchain1417: piece failed twice, rc $rc"; exit "$rc"; fi; sleep 30 ;;
  esac
done
