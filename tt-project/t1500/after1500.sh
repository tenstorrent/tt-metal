#!/bin/bash
# Task 1500: after the one job ended, copy its small records beside the scripts, write the table, commit them.
# CPU only, seconds; touches no device. Run from the wait's on_pass_cmd or by hand (safe to run twice).
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1500; O=/home/smarton/fasth3/data/t1500/out/dn1
cd "$R" || exit 1
for i in 1 2 3 4 5 6; do [ -e "$D/c1.done" ] && break; sleep 10; done   # the chain writes it within a poll of the job's end
mkdir -p "$D/job"
for f in "$O"/telem.*.jsonl "$O/results.jsonl" "$O/load.txt"; do
  [ -e "$f" ] || continue
  if [ "$(stat -c %s "$f")" -gt 5000000 ]; then gzip -c "$f" > "$D/job/$(basename "$f").gz"; else cp -f "$f" "$D/job/"; fi
done
log=/var/log/tt-device-broker/2026-12-08_114931_075.log
if [ -e "$log" ]; then
  tail -n 20 "$log" | cut -c1-400 > "$D/job/broker-075.last20.txt"
  grep -n -m1 -E 'error|Error|FAILED|Traceback|refus' "$log" | cut -c1-400 > "$D/job/broker-075.first-error.txt"
fi
timeout 20 tt-device-mcp status -j 075 2>/dev/null | head -8 | cut -c1-200 > "$D/job/broker-075.status.txt"
t=$(ls "$O"/telem.*.jsonl 2>/dev/null | head -1)
if [ -n "$t" ] && [ -e "$O/results.jsonl" ]; then
  nice -n 19 python3 "$D/post1500.py" "$t" "$O/results.jsonl" > "$D/job/clock-limit.txt" 2>&1
  echo "post rc=$?" >> "$D/job/clock-limit.txt"
  [ -e "$t.table.json" ] && cp -f "$t.table.json" "$D/job/"
else
  echo "no telemetry or results file in $O" > "$D/job/clock-limit.txt"
fi
p="tt-project/t1500/job"
for f in c1.log c1.state c1.done c1.ran c1.refused c1.spec; do [ -e "$D/$f" ] && p="$p tt-project/t1500/$f"; done
"$R/tt-project/harness/bin/tp-commit" "tt-project: t1500 job records, chain state, table

Co-Authored-By: Claude <noreply@anthropic.com>" $p 2>&1 | tail -1
exit 0
