#!/bin/bash
# Task 1895, run 7734. The coordinator's update of 17:25 PST 12-15: "If a render's block time rises by more than
# 15 % after 18:00 PST against its blocks before, write one ROWS note with both block times and the box's 1-minute
# load, and the coordinator sets the flag". Read only, model-free. Every 20 min, per line of rate1895.list
# (`HOST CASE BASE_S`), one ssh read of the render folder: the box's 1-minute load, the age of the newest block
# state and the last 20 "state saved" lines of run.log. Seconds a computed block = elapsed seconds between the first
# and the last of those lines within the newest forward / computed blocks between them (Flash drops blocks 7, 22 and
# 23 of the 50 of a forward: they cost no compute and do not count); a look with fewer than 10 computed blocks in
# the newest forward, or whose newest block state is over 20 min old (decode, pause), gives no figure. One line per
# look in state/CASE/RATE.log. Over 115 % of BASE_S on two looks in a row: one ROWS note (under 900 characters), once
# a case (state/CASE/RATE-NOTED). It changes, starts and stops nothing on a box. Ends when every listed case has
# state/CASE/rewatch.done (the clip's DONE), on state/rate.stop, or after 24 h. `rate1895.sh once` does one look.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; LIST=$X/rate1895.list
S=/home/smarton/fasth3/data/t1895-author/state; T=/mnt/raid/smarton/fasth3-t1895; TTP=$R/tt-project/harness/bin/ttp
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "[rate1895 $(date -u +%FT%TZ)] $*"; }
pst() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
one() {  # one HOST CASE BASE: a line in RATE.log; the note when over the line twice in a row
  local H=$1 C=$2 base=$3 sc s D out load age fig spb f b1 b2 n pct prev
  sc=${C%-s*}; s=${C#*-s}; D=$T/ref-$sc-s$s; mkdir -p $S/$C
  out=$(timeout 40 $RSH $H "bash -s -- $D" <<'REMOTE'
cd "$1" 2>/dev/null || { echo NODIR; exit 0; }
echo "LOAD $(cut -d' ' -f1 /proc/loadavg)"
new=$(ls -t blockstate-f*.pt 2>/dev/null | head -n 1)
[ -n "$new" ] && echo "AGE $(( $(date +%s) - $(stat -c %Y "$new") ))"
grep -a 'state saved as blockstate-f' run.log | tail -n 20 | sed -n 's/^\[[0-9:]* + *\([0-9]*\)s\] forward [0-9]*: block [0-9]*\/50 state saved as blockstate-f\([0-9]*\)-b\([0-9]*\)\.pt.*/ROW \1 \2 \3/p'
REMOTE
  ) || { say "$C: no read of $H"; return 0; }
  load=$(sed -n 's/^LOAD //p' <<< "$out"); age=$(sed -n 's/^AGE //p' <<< "$out")
  # newest forward only, the trailing stretch with rising elapsed seconds; cum = block - dropped blocks at or below it
  fig=$(awk '$1 == "ROW" { e[++k] = $2 + 0; f[k] = $3 + 0; b[k] = $4 + 0 }
    function cum(x) { return x - (x >= 7) - (x >= 22) - (x >= 23) }
    END { if (k < 2) exit; i = k; while (i > 1 && f[i-1] == f[k] && e[i-1] < e[i] && b[i-1] < b[i]) i--;
          n = cum(b[k]) - cum(b[i]); if (n < 10) { print "few", f[k], b[i], b[k], n; exit }
          printf "%d %d %d %d %d\n", (e[k] - e[i]) / n + 0.5, f[k], b[i], b[k], n }' <<< "$out")
  read -r spb f b1 b2 n <<< "${fig:-none 0 0 0 0}"
  case "$spb" in ''|*[!0-9]*) echo "$(date +%s) $(pst) no figure ($spb; forward $f blocks $b1-$b2, $n computed; newest block state ${age:-?} s old; load ${load:-?})" >> $S/$C/RATE.log; rm -f $S/$C/RATE-OVER; return 0 ;; esac
  if [ "${age:-99999}" -gt 1200 ]; then echo "$(date +%s) $(pst) no figure (newest block state $age s old; load ${load:-?})" >> $S/$C/RATE.log; rm -f $S/$C/RATE-OVER; return 0; fi
  pct=$(( (spb * 100 + base / 2) / base - 100 ))
  echo "$(date +%s) $(pst) $spb s a computed block (forward $f, blocks $b1-$b2, $n computed) against $base s: $pct %; load ${load:-?}" >> $S/$C/RATE.log
  [ "${ONCE:-0}" = 1 ] && tail -n 1 $S/$C/RATE.log
  if [ $(( spb * 100 )) -le $(( base * 115 )) ]; then rm -f $S/$C/RATE-OVER; return 0; fi
  if [ ! -e $S/$C/RATE-OVER ]; then echo "$spb" > $S/$C/RATE-OVER; return 0; fi
  [ -e $S/$C/RATE-NOTED ] && return 0
  prev=$(cat $S/$C/RATE-OVER)
  note="ROWS arm A protocol, block time (task #1895, $(pst)): ex2 seed $s on $H now takes $spb s a computed block (forward $f of 6, blocks $b1-$b2; the look 20 min before: $prev s) against $base s before 18:00 PST 12-15: +$pct %, over the 15 % line. The box's 1-minute load: ${load:-not read}. The render runs on at 15 threads on its own cores; nothing was changed or stopped. Written by the block-time watch of task 1895 (author/rate1895.sh, no model); its looks are in state/$C/RATE.log on the project host. No verdict of ours."
  if timeout 90 $TTP note "$note" > /dev/null 2>&1; then echo "$(pst): $note" > $S/$C/RATE-NOTED; say "$C: note posted ($spb s against $base s)"; else say "$C: the note was not posted, next look tries again"; fi
}
t0=$(date +%s)
while :; do
  open=0
  while read -r H C base; do
    case "$H" in ''|'#'*) continue ;; esac
    [ -e $S/$C/rewatch.done ] && continue
    open=$((open + 1)); one $H $C $base
  done < <(grep -v '^#' $LIST)
  [ "${1:-}" = once ] && exit 0
  [ $open = 0 ] && { say "every listed render has DONE"; exit 0; }
  [ -e $S/rate.stop ] && { say "rate.stop: leaving"; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 86400 ] && { say "24 h: leaving"; exit 0; }
  sleep 1200
done
