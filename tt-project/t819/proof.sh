#!/bin/bash
# tt-project/t819/proof.sh: the proof of fasth3-score's exabox route (task 819, user msg 1108).
# Waits for the VBench environment on exabox (score-stage.sh status, one read a minute), scores the six
# clips of proof/proof.list there (their blx04 rows: proof/blx04-rows.txt), compares them (compare.py) into
# proof/RESULT.md and, when every score is within 0.005 of blx04's, removes state/fasth3-score/exabox-off,
# so `fasth3-score --list` takes the route by default from then on.
# Exit 0: proved. 3: the env build failed. 4: staging not ready in 45 min. 5: scores missing or different.
set -u
T=$(cd "$(dirname "$0")" && pwd); TP=$(dirname "$T"); P=$T/proof
for i in $(seq 45); do
  out=$("$TP/exabox/score-stage.sh" status 2>&1); rc=$?
  echo "[proof $(date +%T)] staging rc=$rc: $(echo "$out" | tr '\n' ' ')"
  [ $rc = 0 ] && break
  if grep -q ENV_FAILED <<<"$out"; then echo "PROOF_FAILED the env build failed"; exit 3; fi
  [ "$i" -lt 45 ] || { echo "PROOF_FAILED staging not ready after 45 min"; exit 4; }
  sleep 60
done
"$TP/harness/bin/fasth3-score" --exabox --list "$P/proof.list" 2>&1 | tee "$P/driver.out"; rc=${PIPESTATUS[0]}
echo "[proof $(date +%T)] driver rc=$rc"
python3 "$T/compare.py" "$P" "$TP/state/fasth3-score/exabox" > "$P/RESULT.md"; crc=$?
cat "$P/RESULT.md"
if [ $rc = 0 ] && [ $crc = 0 ]; then
  rm -f "$TP/state/fasth3-score/exabox-off"
  ttp progress report result --key proof "exabox scoring proof passed: $(sed -n 1p "$P/RESULT.md")" || true
  ttp note "fasth3-score exabox route works end to end (#819 proof: $(sed -n 1p "$P/RESULT.md")). Command: tt-project/harness/bin/fasth3-score --list FILE (lists with more than 4 clips left go to exabox by themselves; --exabox forces it, --local keeps blx04). Limits: CPU-only Slurm jobs on a whole node, at most 2 nodes at once, at most 30 min a job, up to 24 scoring processes a node; the call blocks until the logs are back, so start it with: ttp detach <name> --idle-ok 'waits on exabox Slurm jobs' -- tt-project/harness/bin/fasth3-score --list FILE" || true
  echo "PROOF_OK"; exit 0
fi
echo "PROOF_FAILED driver rc=$rc compare rc=$crc"; exit 5
