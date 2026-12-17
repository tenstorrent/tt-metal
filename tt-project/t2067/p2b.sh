#!/bin/bash
# task 2067 phase 2b: remove the four folders whose result copies passed sha256 on the project host (t1659 and t1917
# at once; t1895 and t1631 once the copy job copy2067 has ended), close their ledger entries, final df.
# Safe to run again: a folder already gone is logged GONE, an entry already closed is left alone.
# Exit 0 and a last line `PHASE2B OK` only when all four folders are gone and their four entries are closed.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8429
W=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8481
cd /home/smarton/fasth3/tt-metal || exit 9
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
ok=1
pst() { TZ=America/Los_Angeles date '+%H:%M:%S %Z'; }
passed() { grep -Eq "^CHECK $1 rc=0 expect=([0-9]+) list=\1 bad=0" $R/copy2067.log; }

host_check() {  # $1 list of target folders: each file matched to a host copy by sha256 still has that copy, same size
  python3 - $R/inv/matched.tsv "$1" <<'EOF'
import os, sys
targets = [l.strip() for l in open(sys.argv[2]) if l.strip()]
n = bad = 0
for l in open(sys.argv[1]):
    f = l.rstrip("\n").split("\t")
    if len(f) < 4 or f[2].split("/")[0] not in targets or not f[3].startswith("/"):
        continue
    n += 1
    if not (os.path.isfile(f[3]) and os.path.getsize(f[3]) == int(f[1])):
        bad += 1
        if bad <= 10:
            print("HOSTCOPY MISSING OR CHANGED", f[3])
print(f"host copies of matched files: {n} checked, {bad} missing or changed")
sys.exit(1 if bad else 0)
EOF
}

remove_stage() {  # $1 tag, $2 list file; 0 when the box's removal script ended with rc 0
  local tag=$1 list=$2 try rc
  echo "STAGE $tag targets: $(tr '\n' ' ' < $list) at $(pst)"
  python3 $R/rm/verify-cover.py $list || { echo "STAGE $tag STOP: verify-cover failed; nothing removed"; return 5; }
  host_check $list || { echo "STAGE $tag STOP: a host copy is missing or changed; nothing removed"; return 6; }
  for try in 1 2 3; do
    $R/rm/run-rm.sh $tag $list > $W/rm-$tag.log 2>&1; rc=$?
    cat $W/rm-$tag.log >> $W/rm-$tag.all.log
    echo "STAGE $tag try $try: run-rm rc=$rc at $(pst)"
    grep -E '^(START|END|REMOVED|SKIP|FAILED|GONE|STOP|fresh:|entries new|remote rc|/dev/)' $W/rm-$tag.log
    echo "UNLINK lines: $(grep -c '^UNLINK' $W/rm-$tag.log)"
    grep -q '^remote rc=0$' $W/rm-$tag.log && return 0
    # one more try only for a route fault (ssh cut, box lock busy); anything else is left to a person's read
    if grep -Eq '^remote rc=(255|75)$|^fresh: incomplete' $W/rm-$tag.log; then sleep $((try * 90)); continue; fi
    return 7
  done
  return 8
}

confirm() {  # $1 tag: free space and the folders left on the box, into $W/final-$1.txt
  local f=$W/final-$1.txt try
  for try in 1 2 3; do
    ttp lock --cpu yyz2-c31u02 -- timeout 300 $SSH yyz2-c31u02 'nice -n 19 bash -s' > $f 2>&1 <<'EOR'
cd /mnt/raid/smarton || exit 1
echo "FINAL $(date -u +%FT%TZ) avail=$(df -B1 --output=avail /mnt/raid | tail -1 | tr -d ' ')"
df -h /mnt/raid | tail -1
for d in fasth3-*; do if [ -d "$d" ]; then echo "LEFT $d $(timeout 120 du -sxB1 "$d" 2>/dev/null | cut -f1)"; fi; done
echo END-FINAL
EOR
    echo "confirm $1 try $try rc=$? at $(pst)"
    if grep -q '^END-FINAL$' $f; then cat $f; return 0; fi
    sleep $((try * 90))
  done
  echo "confirm $1: no complete answer from the box"; return 1
}

entry_open() {  # 0 open, 1 closed, 2 the ledger could not be read
  local l
  l=$(ttp machines change list yyz2-c31u02 2>/dev/null) || return 2
  grep -q '^#[0-9]' <<< "$l" || return 2
  grep -q "^#$1 " <<< "$l" && return 0
  return 1
}

close_entries() {  # $1 tag, then id:entry pairs; closes an entry only when its folder is logged removed and is not on the box
  local tag=$1 pair id e s; shift
  for pair in "$@"; do
    id=${pair%%:*}; e=${pair##*:}
    if grep -Eq "^(REMOVED fasth3-$id .* rc=0|GONE .*fasth3-$id( |/|:|\$))" $W/rm-$tag.all.log 2>/dev/null \
       && grep -q '^END-FINAL$' $W/final-$tag.txt 2>/dev/null && ! grep -q "^LEFT fasth3-$id " $W/final-$tag.txt; then
      entry_open $e; s=$?
      if [ $s = 0 ]; then
        ttp machines change close $e --why "task #2067: folder removed after sha256-checked copies of every result file on the project host (rm-$tag.log); undo not to be run again" 2>&1 | tail -1
        entry_open $e; s=$?
      fi
      if [ $s = 1 ]; then echo "CLOSED #$e fasth3-$id"; else echo "NOTCLOSED #$e fasth3-$id: ledger state $s (0 still open, 2 not readable)"; ok=0; fi
    else echo "NOTCLOSED #$e fasth3-$id: not removed or not confirmed gone"; ok=0; fi
  done
  return 0
}

# stage d: the two folders whose copies are already checked
: > $W/s1.list
for id in t1659 t1917; do
  if passed $id; then echo fasth3-$id >> $W/s1.list; else echo "KEEP fasth3-$id: its copy check did not pass; folder stays"; ok=0; fi
done
if [ -s $W/s1.list ]; then remove_stage d $W/s1.list; echo "STAGE d rc=$?"; fi
if confirm d; then close_entries d t1659:8772 t1917:10693; else echo "NOTCLOSED #8772 #10693: no confirmation from the box"; ok=0; fi

# stage e: the two folders whose copies are still on the way
t0=$(date +%s)
while [ ! -e $R/copy2067.rc ]; do
  if [ $(( $(date +%s) - t0 )) -gt 25200 ]; then echo "PHASE2B STOP: copy job not finished after 7 h; fasth3-t1895 and fasth3-t1631 stay"; exit 3; fi
  if [ ! -d /proc/3543881 ] && [ ! -d /proc/3543893 ]; then
    sleep 30
    [ -e $R/copy2067.rc ] || { echo "PHASE2B STOP: the copy job is gone without an exit code; fasth3-t1895 and fasth3-t1631 stay"; exit 4; }
  fi
  sleep 60
done
echo "COPYRC $(cat $R/copy2067.rc) at $(pst)"
grep -E '^(COPY|CHECK|ALL) ' $R/copy2067.log | tail -9
: > $W/s2.list
for id in t1895 t1631; do
  if passed $id; then echo fasth3-$id >> $W/s2.list; else echo "KEEP fasth3-$id: its copy check did not pass; folder stays"; ok=0; fi
done
if [ -s $W/s2.list ]; then remove_stage e $W/s2.list; echo "STAGE e rc=$?"; fi
if confirm e; then
  close_entries e t1895:10538 t1631:8559
  for d in $(sed -n 's/^LEFT \(fasth3-[^ ]*\) .*/\1/p' $W/final-e.txt); do
    case $d in fasth3-checks|fasth3-score|fasth3-t1735|fasth3-t1678) ;; *) echo "LEFT not expected: $d"; ok=0 ;; esac
  done
else echo "NOTCLOSED #10538 #8559: no confirmation from the box"; ok=0; fi
if [ $ok = 1 ]; then echo "PHASE2B OK at $(pst)"; exit 0; fi
echo "PHASE2B PARTIAL at $(pst)"; exit 2
