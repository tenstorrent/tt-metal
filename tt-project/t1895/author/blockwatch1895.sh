#!/bin/bash
# blockwatch1895.sh [LIST]: on the project host, the waiter of order 6316 (2026-12-15) for the renders that save
# block states. Every 120 s one read-only ssh per listed `HOST CASE`. A render counts as gone when
#   - its box gives no answer on 3 looks in a row, or
#   - it has no DONE and its python process (the pid file of the render folder, command line ref1517.py) does not
#     run on 2 looks in a row, or
#   - it runs, fewer than 6 forwards are saved, and nothing new (block state, forward state, run.log line) has
#     appeared within three block times (3 x BT seconds; BT from the environment, 330 if unset).
# Then one line goes into state/CASE/GONE: the task's wake probe (probe1895.sh) exits 0 on that file, and the woken
# run resumes the render from the newest block state. A later look that finds the render running well moves GONE to
# GONE.<unix>.seen. Starts and stops nothing on a box. Ends when every listed render has DONE, when the list is
# empty, or when blockwatch.stop lies in the state folder; at most 40 h.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; LIST=${1:-$X/blockcopy1895.list}
S=/home/smarton/fasth3/data/t1895-author/state; T=/mnt/raid/smarton/fasth3-t1895; BT=${BT:-330}
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "[blockwatch1895 $(date -u +%FT%TZ)] $*"; }
pst() { TZ=America/Los_Angeles date '+%H:%M:%S PST %m-%d'; }
mkdir -p $S
gone() {  # CASE HOST reason
  [ -e $S/$1/GONE ] && return 0
  echo "$(pst): $1 on $2: $3" > $S/$1/GONE.tmp && mv $S/$1/GONE.tmp $S/$1/GONE; say "GONE $1 on $2: $3"
}
one() {  # one HOST CASE: rc 3 the render has DONE, else 0
  local A=$1 C=$2 sc s D out tag alive n now newest name state k
  sc=${C%-s*}; s=${C#*-s}; D=$T/ref-$sc-s$s; mkdir -p $S/$C
  out=$(timeout 40 $RSH $A "bash -s -- $D" <<'REMOTE'
cd "$1" 2>/dev/null || { echo NODIR; exit 0; }
[ -e DONE ] && { echo DONE; exit 0; }
p=$(cat pid 2>/dev/null); alive=0
[ -n "$p" ] && grep -qa 'ref1517.py' /proc/$p/cmdline 2>/dev/null && alive=1
n=$(ls forward??.pt 2>/dev/null | wc -l)
newest=$(ls -t blockstate-f?-b??.pt forward??.pt run.log 2>/dev/null | head -1)
echo "LOOK $alive $n $(date +%s) $(stat -c %Y "${newest:-.}" 2>/dev/null || echo 0) ${newest:-none} $(ls blockstate-f?-b??.pt 2>/dev/null | sort | tail -1)"
REMOTE
  ) || out=""
  if [ -z "$out" ]; then
    k=$(( $(cat $S/$C/.noanswer 2>/dev/null || echo 0) + 1 )); echo $k > $S/$C/.noanswer
    say "$C: $A gave no answer (look $k in a row)"
    [ $k -ge 3 ] && gone $C $A "the box gave no answer on $k looks in a row (since about $(( k * 2 )) min)"
    return 0
  fi
  rm -f $S/$C/.noanswer
  grep -q '^DONE$' <<< "$out" && return 3
  read -r tag alive n now newest name state <<< "$(grep '^LOOK ' <<< "$out" | head -1)"
  [ "${tag:-}" = LOOK ] || { say "$C: no render folder on $A"; return 0; }
  echo "$(date +%s) $alive $n $(( now - newest )) $name ${state:-none}" > $S/$C/.look.tmp && mv $S/$C/.look.tmp $S/$C/BLOCK-LOOK
  if [ "$alive" != 1 ]; then
    k=$(( $(cat $S/$C/.norun 2>/dev/null || echo 0) + 1 )); echo $k > $S/$C/.norun
    [ $k -ge 2 ] && gone $C $A "no render process runs and the clip has no DONE ($n forwards saved, newest block state ${state:-none})"
    return 0
  fi
  rm -f $S/$C/.norun
  if [ "$n" -lt 6 ] && [ $(( now - newest )) -gt $(( 3 * BT )) ]; then
    gone $C $A "the render runs but nothing new for $(( now - newest )) s, over three block times of $BT s ($n forwards saved, newest block state ${state:-none})"
    return 0
  fi
  [ -e $S/$C/GONE ] && { mv $S/$C/GONE $S/$C/GONE.$(date +%s).seen; say "$C: runs again on $A ($n forwards saved, newest ${state:-none})"; }
  return 0
}
end=$(( $(date +%s) + 144000 ))
while [ "$(date +%s)" -lt $end ]; do
  [ -e $S/blockwatch.stop ] && { say "blockwatch.stop is here: leaving"; exit 0; }
  open=0; lines=0
  while read -r A C _; do
    case $A in ''|\#*) continue ;; esac
    lines=$((lines + 1))
    one $A $C < /dev/null; [ $? = 3 ] || open=$((open + 1))
  done < <(grep -v '^ *#' "$LIST" 2>/dev/null)
  [ $lines -gt 0 ] && [ $open = 0 ] && { say "every listed render has DONE"; exit 0; }
  sleep 120
done
say "40 h are over: leaving"; exit 0
