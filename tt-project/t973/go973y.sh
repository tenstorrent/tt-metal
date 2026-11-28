#!/bin/bash
# t973: write the go file land973y.sh waits for, once `ttp checks` passed on the exact head (checks.out names it;
# checks.rc alone can be an earlier head's) and the lean check passed on it.
R=${1:?run dir}; X=${2:?full head}; S=${X:0:12}
for i in $(seq 1 360); do
  if grep -q "check(s) passed on $S" "$R/checks.out" 2>/dev/null && [ "$(cat "$R/checks.rc" 2>/dev/null)" = 0 ] &&
    python3 -I -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('verdict') == 'pass' and d.get('head') == sys.argv[2] else 1)" "$R/ponytail.json" "$X"; then
    touch "$R/e2e/go-$S"; echo "go-$S written $(TZ=America/Los_Angeles date '+%H:%M PST')"; exit 0
  fi
  sleep 20
done
echo "no checks pass and lean pass on $S after 2 h"; exit 3
