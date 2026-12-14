#!/bin/bash
# Task 1854, detached chain: wait for copy-mid, sha256 precheck, removals on yyz2-d35u02, ledger, notes, result file.
# Every failure ends it non-zero with a FAIL line (a model run then reads the log). Safe to run twice: folders
# already removed are skipped (remove-*.out), ledger steps are skipped once their done-* file exists.
set -u -o pipefail
ROOT=/home/smarton/fasth3/tt-metal
H=$ROOT/tt-project/t1854; R=$ROOT/tt-project/state/runs/7232; T=$ROOT/tt-project/harness/bin/ttp
export PATH=$ROOT/tt-project/harness/bin:$PATH
cd "$H" || exit 9
say(){ echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*"; }
fail(){ say "FAIL step $1 (exit $2): $3"; exit "$2"; }
gib(){ awk -v m="$1" 'BEGIN{printf "%.1f", m/1024}'; }

# 1. the copy
n=0
while [ ! -s "$R/copy-mid.rc" ]; do
  [ -d "/proc/$(cat "$R/copy-mid.started")" ] || { sleep 5; [ -s "$R/copy-mid.rc" ] || fail copy 20 "copy-mid is gone and left no rc"; }
  n=$((n+1)); [ "$n" -le 720 ] || fail copy 20 "copy-mid still runs after 4 h"
  sleep 20
done
c=$(cat "$R/copy-mid.rc"); say "copy-mid ended rc $c; $(tail -1 "$R/copy-mid.log" | cut -c1-200)"
[ "$c" = 0 ] || fail copy 21 "copy-mid ended rc $c"
[ "$(cat "$R/copy-extra.rc" 2>/dev/null)" = 0 ] || fail copy 21 "copy-extra did not end 0"

# 2. sha256 of every copy, and the box files against the manifest
t=1
while :; do
  ./precheck1854.sh > precheck.out 2>&1; c=$?
  say "precheck try $t rc $c: $(grep -E '^(PRECHECK|VERIFY)' precheck.out | tr '\n' ';' | cut -c1-600)"
  [ "$c" = 0 ] && [ "$(tail -1 precheck.out)" = "PRECHECK: pass" ] && break
  [ "$c" = 2 ] && [ "$t" -lt 5 ] || fail precheck 22 "precheck did not pass (rc $c)"
  t=$((t+1)); sleep 120
done

# 3. removals, one helper call per folder; a note per group
arms=$(awk -F'\t' '$1=="d" && $4 ~ /^out\/[^\/]+$/ {print $4}' box-manifest.tsv | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $arms | wc -w)" = 18 ] || fail list 23 "expected 18 out folders in the manifest, got $(echo $arms | wc -w)"
mib(){ s=0; for x in "$@"; do v=$(sed -n 's/^REMOVED: .*(\([0-9][0-9]*\) MiB.*/\1/p' "remove-$(echo "$x" | tr '/' '_').out" | tail -1); [ -n "$v" ] || return 1; s=$((s+v)); done; echo "$s"; }
group(){
  g=$1; label=$2; shift 2; t=1
  while :; do
    ./remove1854.sh "$@" > "rm-$g.try$t.log" 2>&1; c=$?
    say "remove $g try $t rc $c: $(tr '\n' ';' < "rm-$g.try$t.log" | cut -c1-1800)"
    [ "$c" = 0 ] && break
    grep -q '(rc 75)\|(rc 255)\|(rc 124)' "rm-$g.try$t.log" && [ "$t" -lt 5 ] || fail "remove-$g" 23 "$(tail -1 "rm-$g.try$t.log" | cut -c1-300)"
    t=$((t+1)); sleep 120
  done
  m=$(mib "$@") || fail "remove-$g" 25 "a folder of $g has no REMOVED line"
  last="remove-$(echo "${@: -1}" | tr '/' '_').out"
  a=$(for x in "$@"; do sed -n 's/^avail after MiB: *\([0-9][0-9]*\).*/\1/p' "remove-$(echo "$x" | tr '/' '_').out"; done | sort -n | tail -1)
  eval "mib_$g=$m"; avail=$a
  "$T" note "FREED d35u02: $label $(gib "$m") GiB, free now $(gib "$a") GiB" > "note-$g.out" 2>&1; say "note $g rc $?"
}
group t1736 "t1736" t1736
group t1812 "t1812" t1812
group out "the 18 result folders under out/" $arms

# 4. ledger
if [ ! -e done-9826 ]; then
  "$T" machines change close 9826 --why "folder t1736 removed by task 1854 on 12-14; its results are on blx04 in /home/smarton/fasth3/data/d35u02-out with equal sha256" > ledger-9826.out 2>&1; c=$?
  say "ledger close 9826 rc $c: $(head -2 ledger-9826.out | tr '\n' ' ' | cut -c1-200)"; [ "$c" = 0 ] || fail ledger 24 "close 9826 rc $c"; : > done-9826
fi
if [ ! -e done-9810 ]; then
  J=/mnt/raid/smarton/fasth3-d35u02
  "$T" machines change edit 9810 --what "task 1736: job files copied into the lane folder $J (bin/job1736.sh, bin/run1736.sh, in/drive_flash1736.py, tasks/t1736-sol6.env, tasks/t1736-lofi3456.env) for the Flash 10 s Sol measurement; its results folders $J/out/fl1736-* were removed by task 1854 on 12-14 (copies on blx04: /home/smarton/fasth3/data/d35u02-out, sha256 equal)" \
    --undo "ssh -o BatchMode=yes yyz2-d35u02 rm -rf $J/bin/job1736.sh $J/bin/run1736.sh $J/in/drive_flash1736.py $J/tasks/t1736-sol6.env $J/tasks/t1736-lofi3456.env" > ledger-9810.out 2>&1; c=$?
  say "ledger edit 9810 rc $c: $(head -2 ledger-9810.out | tr '\n' ' ' | cut -c1-200)"; [ "$c" = 0 ] || fail ledger 24 "edit 9810 rc $c"; : > done-9810
fi

# 5. result file, committed
{
  echo "t1736_mib=$mib_t1736"; echo "t1812_mib=$mib_t1812"; echo "out_mib=$mib_out"; echo "out_folders=18"
  echo "freed_mib=$((mib_t1736 + mib_t1812 + mib_out))"; echo "avail_after_mib=$avail"
  echo "precheck=$(grep -E '^(PRECHECK|VERIFY)' precheck.out | tr '\n' ';')"
  echo "ledger=9826 closed; 9810 edited (the removed out/fl1736-* folders); 9868 edited earlier; 9791 open"
  echo "ended=$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M PST')"
} > drive-result.txt
cd "$ROOT" && tt-project/harness/bin/tp-commit "tt-project: t1854 result of the removal chain on yyz2-d35u02

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1854/drive-result.txt > "$H/commit.out" 2>&1; c=$?
say "tp-commit rc $c: $(tail -1 "$H/commit.out" | cut -c1-200)"; [ "$c" = 0 ] || fail commit 26 "tp-commit rc $c"
say "CHAIN DONE: freed $(gib $((mib_t1736 + mib_t1812 + mib_out))) GiB, free now $(gib "$avail") GiB"
