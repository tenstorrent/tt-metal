#!/bin/bash
# t821: once chain821c2 has ended, read blx04 unit job 973's result, record it and write the done hand-off to
# $TTP_RESULT (the daemon sets it for an on_pass_cmd). Starts no job, no scoring, no push. Safe to run twice.
# Exit 1: the unit job did not pass (or a record step failed): the output is the diagnosis and the task wakes.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t821
O=/home/smarton/fasth3/data/t821/out/unit2
L=$O/run.last.log
[ -e "$L" ] || L=$O/run.log
OUT=${TTP_RESULT:?TTP_RESULT is not set}
cd /home/smarton/fasth3/tt-metal || exit 1

row=$(grep -a '^unit2\.[0-9] job=' "$D/chain821c.results" 2>/dev/null | tail -1)
job=$(sed -n 's/.* job=\([0-9][0-9]*\) .*/\1/p' <<< "$row")
line=$(grep -aE '^=+ .*(passed|failed|error)' "$L" 2>/dev/null | tail -1 | sed 's/^=* *//; s/ *=*$//')
if [ ! -e "$O/ok" ] || [ -z "$job" ] || ! grep -qE '^[0-9]+ passed' <<< "$line" || grep -qiE 'failed|error' <<< "$line"; then
  echo "t821 unit2 did not pass. chain row: ${row:-none}; pytest line: ${line:-none}"
  echo "--- chain821c.results"; tail -5 "$D/chain821c.results" 2>/dev/null
  echo "--- first error line of $L"; grep -anm1 -E 'error|Error|FAILED|Traceback|refus|\[t821\]' "$L" 2>/dev/null
  echo "--- last 20 lines of $L"; tail -20 "$L" 2>/dev/null
  exit 1
fi

now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
sentence="The device code these fixes touch passed its device check on blx04 (unit job $job: $line)."
grep -q "^- Result of unit job $job" "$P/t772/RESULTS.md" ||
  printf -- '- Result of unit job %s (recorded %s): passed, `%s`. Log: %s\n' "$job" "$now" "$line" "$L" >> "$P/t772/RESULTS.md"
tail -25 "$L" > "$O/tail.txt"
tmp=$(mktemp -d) || exit 1
/home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/data/t821/mkresult3335.py pass "$sentence" "$O/tail.txt" "$tmp/result.json" || exit 1
"$P/harness/bin/tp-commit" "tt-project: t821 unit job $job result and the final message" \
  tt-project/t772/RESULTS.md tt-project/t821/message-draft.md || { echo "tp-commit failed"; exit 1; }
mine=$("$P/harness/bin/tp-commit" --check 2>&1 | grep -E 'tt-project/(t821|t772)/' || true)
[ -z "$mine" ] || { echo "tracked t821/t772 files left modified in the root:"; echo "$mine"; exit 1; }
# the review reads the ponytail verdict beside the hand-off
[ -e "$(dirname "$OUT")/ponytail.json" ] || cp "$P/state/runs/3335/ponytail.json" "$(dirname "$OUT")/"
cp "$tmp/result.json" "$OUT" && rm -rf "$tmp"
echo "t821: unit job $job passed ($line); done hand-off written to $OUT"
