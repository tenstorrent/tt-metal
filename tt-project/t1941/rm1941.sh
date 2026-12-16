#!/bin/bash
# task 1941: removal of task 1936's own files in FastH3's lane folder on om-f3-gbh02 (ledger entry 10846; rule of message id 5106).
# run on the box: ssh om-f3-gbh02 bash -s [dry] < rm1941.sh   (dry: every gate and check, nothing removed)
# Only fixed paths under /mnt/sulphur/fasth3. Each path is checked again right before it goes; a path that fails a check stays.
# The ErosMax leaf is a folder of links into the serving project's cache: only the link names are deleted (find -P, -xdev, -delete),
# never a target; nothing outside the lane folder is read. ROUTE, ROUTE.before-t1936, bin/ and jobs/ stay. nice 19, idle I/O class.
set -u
cd / || exit 2
T=/mnt/sulphur/fasth3
LEAFNAME=comfy_pruned_v1t_40222982712_resident_adaln
LEAF=$T/cache/dit/minimax-h3/$LEAFNAME
me=$(id -un)
DRY=${1:-}
[ -s $T/LANE ] && [ "$(cat $T/LANE)" = "$T" ] || { echo "RM REFUSE-ALL $T is not the lane folder"; exit 2; }
avail() { df -BK --output=avail $T | tail -1 | tr -dc 0-9; }
echo "RM START${DRY:+ ($DRY)} $(hostname) user $me $(date -u +%FT%TZ) free $(avail) KiB"

# gate 1: no job of the lane runs or waits, and nobody holds job.lock
if [ -s $T/submit.state ]; then
  read -r id tag _ < $T/submit.state
  case $id in ''|*[!0-9]*) echo "RM REFUSE-ALL submit.state unreadable"; exit 3;; esac
  st=$(timeout 20 /usr/local/bin/tt-device-mcp status -j "$id" 2>&1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | sed -n 's/^ *Status: *\([A-Za-z_-]*\).*/\1/p' | head -n 1 | tr A-Z a-z)
  echo "RM lane's last job $id ($tag): status '${st}'"
  case $st in completed|failed|killed|ended|stopped|cancelled|canceled|preempted|timeout) ;; *) echo "RM REFUSE-ALL the lane's last job is not ended"; exit 3;; esac
fi
inq=$(timeout 20 /usr/local/bin/tt-device-mcp status 2>&1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | awk '/^RECENT/{exit} {print}' | grep -c -F "$T/")
[ "$inq" -eq 0 ] || { echo "RM REFUSE-ALL $inq running or waiting broker line(s) name the lane folder"; exit 3; }
if [ -e $T/job.lock ]; then flock -n $T/job.lock true 2> /dev/null || { echo "RM REFUSE-ALL job.lock is held"; exit 3; }; fi

# gate 2: no process uses the lane's t1936 items (args of every user's processes; open files and cwd where we may read them)
inargs=$(ps -eo pid=,user=,args= | grep -F -e "$T/in/t1936" -e "$T/out/t1936" -e "$T/tasks/t1936" -e "drive_flash1936" -e "$LEAFNAME" | grep -v -F -e "grep -F" | wc -l)
[ "$inargs" -eq 0 ] || { echo "RM REFUSE-ALL $inargs process(es) name a t1936 item"; ps -eo pid=,user=,args= | grep -F -e "t1936" -e "$LEAFNAME" | grep -v "grep -F" | cut -c1-200 | head -n 5; exit 3; }
incwd=0; for p in /proc/[0-9]*; do l=$(readlink $p/cwd 2> /dev/null); case $l in $T|$T/*) incwd=$((incwd+1)); echo "RM cwd ${p#/proc/} $l";; esac; done
[ "$incwd" -eq 0 ] || { echo "RM REFUSE-ALL $incwd process(es) have their cwd in the lane"; exit 3; }
echo "RM gates passed: no lane job in the broker, job.lock free, no process names or sits in a t1936 item"

# the leaf name as task 1936's rows record it (read before out/t1936 goes)
names=$(grep -o 'comfy_pruned_v1t_[0-9]*_resident_adaln' $T/out/t1936/rows.jsonl 2> /dev/null | sort -u | tr '\n' ' ')
echo "RM leaf name(s) in out/t1936/rows.jsonl: ${names:-none}"
leaf_ok=no; [ "$names" = "$LEAFNAME " ] && leaf_ok=yes
[ ! -e $T/out/t1936/rows.jsonl ] && [ ! -e $LEAF ] && leaf_ok=gone

chk() {  # common checks of one path; prints why and returns 1 when it must stay
  local P=$1 notours mounts open
  case "$P" in $T/?*) ;; *) echo "RM REFUSE $P not-in-lane"; return 1;; esac
  case "$P" in *..*|*//*) echo "RM REFUSE $P bad-path"; return 1;; esac
  [ -L "$P" ] && { echo "RM REFUSE $P is-a-symlink"; return 1; }
  [ -e "$P" ] || { echo "RM ABSENT $P"; return 1; }
  notours=$(find "$P" -xdev ! -user "$me" | wc -l)
  mounts=$(findmnt -rn -o TARGET | grep -c -e "^$P/" -e "^$P\$")
  open=$(lsof -u "$me" -Fn 2> /dev/null | grep -c -e "^n$P/" -e "^n$P\$")
  [ "$notours" -eq 0 ] && [ "$mounts" -eq 0 ] && [ "$open" -eq 0 ] || { echo "RM REFUSE $P notours=$notours mounts=$mounts open=$open"; return 1; }
  return 0
}
rmfile() {  # one regular file
  local P=$1 kb
  chk "$P" || return
  [ -f "$P" ] || { echo "RM REFUSE $P not-a-regular-file"; return; }
  kb=$(du -x -k "$P" | cut -f1)
  [ -n "$DRY" ] && { echo "RM WOULD file $P kb=$kb"; return; }
  rm -f -- "$P"; echo "RM DONE file $P kb=$kb rc=$? still-there=$([ -e "$P" ] && echo yes || echo no)"
}
rmtree() {  # a folder of our own files: no link and no special file inside
  local P=$1 kb nf nl ns b a
  chk "$P" || return
  [ -d "$P" ] || { echo "RM REFUSE $P not-a-folder"; return; }
  nl=$(find "$P" -xdev -type l | wc -l); ns=$(find "$P" -xdev ! -type f ! -type d ! -type l | wc -l)
  [ "$nl" -eq 0 ] && [ "$ns" -eq 0 ] || { echo "RM REFUSE $P links=$nl special=$ns"; return; }
  kb=$(nice -n 19 ionice -c3 du -sx -k "$P" | cut -f1); nf=$(find "$P" -xdev -type f | wc -l); b=$(avail)
  [ -n "$DRY" ] && { echo "RM WOULD tree $P kb=$kb files=$nf"; return; }
  echo "RM GO tree $P kb=$kb files=$nf ($(date -u +%H:%M:%SZ))"
  nice -n 19 ionice -c3 rm -rf --one-file-system -- "$P"; rc=$?; a=$(avail)
  echo "RM DONE tree $P kb=$kb files=$nf rc=$rc still-there=$([ -e "$P" ] && echo yes || echo no) free-delta=$((a-b))KiB ($(date -u +%H:%M:%SZ))"
}
rmempty() {  # an empty folder
  local P=$1
  chk "$P" || return
  [ -d "$P" ] || { echo "RM REFUSE $P not-a-folder"; return; }
  [ -n "$DRY" ] && { echo "RM WOULD emptydir $P entries=$(ls -A "$P" | wc -l)"; return; }
  rmdir -- "$P" 2> /dev/null; echo "RM DONE emptydir $P rc=$? still-there=$([ -e "$P" ] && echo yes || echo no)"
}

B0=$(avail)
rmfile $T/in/drive_flash1936.py
for e in t1936 t1936b t1936so t1936soa t1936soh t1936sov; do rmfile $T/tasks/$e.env; done
rmtree $T/in/t1936
rmempty $T/in/t1936.new

# the leaf: our own folder of links
if [ "$leaf_ok" = yes ] && chk "$LEAF" && [ -d "$LEAF" ]; then
  others=$(grep -rl -F "$LEAFNAME" $T/tasks $T/in 2> /dev/null | grep -v -e "/tasks/t1936" -e "/in/t1936" -e "drive_flash1936" | wc -l)
  real=$(find "$LEAF" -xdev ! -type l ! -type d | wc -l)
  nl=$(find "$LEAF" -xdev -type l | wc -l)
  out=$(find "$LEAF" -xdev -type l -printf '%l\n' | grep -v -c '^/mnt/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/'"$LEAFNAME"'/')
  kb=$(du -sx -k "$LEAF" | cut -f1)
  if [ "$others" -ne 0 ] || [ "$real" -ne 0 ]; then
    echo "RM REFUSE $LEAF other-task-files-naming-it=$others real-files-inside=$real"
  elif [ -n "$DRY" ]; then
    echo "RM WOULD leaf $LEAF kb=$kb links=$nl links-with-another-target-prefix=$out dirs=$(find "$LEAF" -xdev -type d | wc -l)"
  else
    echo "RM GO leaf $LEAF kb=$kb links=$nl links-with-another-target-prefix=$out"
    find "$LEAF" -xdev -type l -delete; rc1=$?
    left=$(find "$LEAF" -xdev ! -type d | wc -l)
    rc2=-; [ "$left" -eq 0 ] && { find "$LEAF" -xdev -depth -type d -empty -delete; rc2=$?; }
    echo "RM DONE leaf $LEAF links-deleted=$nl rc=$rc1 left-inside=$left rmdir-rc=$rc2 still-there=$([ -e "$LEAF" ] && echo yes || echo no)"
  fi
else
  echo "RM LEAF not removed here: leaf_ok=$leaf_ok (yes: name matched the rows; gone: already removed)"
fi
if [ ! -e "$LEAF" ] || [ -n "$DRY" ]; then rmfile $T/t1936/LEAF-LINKED; rmempty $T/t1936; rmempty $T/cache/t1936-aside; else echo "RM KEEP $T/t1936 and cache/t1936-aside: the leaf is still there"; fi

rmtree $T/out/t1936
for o in t1936so t1936soa t1936soh t1936sov; do rmtree $T/out/$o; done
[ -n "$DRY" ] || sleep 6   # no sync on a serving box: give the journal a moment before the free-space read
B1=$(avail)
echo "RM_END free $B1 KiB, delta over the run $((B1-B0)) KiB ($(date -u +%FT%TZ))"

echo "== after: ls -d of the ledger's items (none expected)"
ls -d $T/in/drive_flash1936.py $T/in/t1936 $T/in/t1936.new $T/tasks/t1936*.env $T/out/t1936* $T/t1936 $T/cache/t1936-aside $LEAF 2>&1 | cut -c1-200
echo "== after: names with 1936 left in the lane (depth 4)"
find $T -xdev -maxdepth 4 -name '*1936*' -printf '%y %p\n' 2> /dev/null | sort | head -n 30
echo "== after: kept (names only)"
ls -d $T/ROUTE $T/ROUTE.before-t1936 $T/bin/hold-health.sh $T/submit.state $T/jobs 2>&1
echo "== after: cache/dit/minimax-h3"
ls $T/cache/dit/minimax-h3 2>&1 | head -n 12
echo AFTER_END
