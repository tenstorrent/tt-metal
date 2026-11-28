#!/bin/bash
# Notes the unprofiled swap on/off A/B of blx04 (chain873) the moment the chain ends, with no model run.
# Launch: ttp detach note873 --idle-ok "waits on chain873 (blx04 broker)" -- bash tt-project/t873/note873.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/tt-metal; AB=/home/smarton/fasth3/data/t873/ab
TTP=$R/tt-project/harness/bin/ttp
for _ in $(seq 1 480); do [ -e "$D/chain873.done" ] && break; sleep 30; done  # at most 4 h
[ -e "$D/chain873.done" ] || { $TTP progress report stall --key note873 "chain873 not ended after 4 h"; exit 1; }
# the chain's state and log are tracked: commit their end state so the root is not left modified
( cd "$D" && $R/tt-project/harness/bin/tp-commit "tt-project: t873 chain873 end state" $(ls chain873.state chain873.log chain873.results chain873.done 2>/dev/null | sed "s|^|tt-project/t873/|") ) > /dev/null 2>&1 || true
rc=$(cat "$D/chain873.done"); last=$(tail -1 "$D/chain873.results" 2>/dev/null || true)
if [ "$rc" != 0 ]; then
  $TTP progress report failure --key note873 "chain873 ended $rc: $last"
  $TTP note "t873: blx04 swap on/off A/B chain ended $rc, no table ($last)" || true; exit 0
fi
out=$($R/tt-project/harness/bin/fasth3-cpu python3 "$D/ab873_table.py" "$AB" --json "$AB/ab873.json")
printf '%s\n' "$out" > "$AB/ab873.txt"
row=$(awk '/^traced replays/{t=1} /^eager calls/{t=0} t && /^sol:s5l24/{print; exit}' <<<"$out" | tr -s ' ')
[ -n "$row" ] || row=$(sed -n '1,8p' <<<"$out" | tr -s ' ' | tr '\n' ';')
msg="t873 blx04 unprofiled A/B, sparse ring call, 10 s shape, real Sol mask (case, swap on ms, swap off ms, off-on a call, x48 a sparse step, x384 a 10 s clip, block spread, block medians on | off): $row [$last; table $AB/ab873.txt; not yet judged]"
$TTP progress report result --key note873 "$msg"
$TTP note "$msg" || true
