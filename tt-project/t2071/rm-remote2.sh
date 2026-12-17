#!/bin/bash
# FastH3 task 2071: remove FastH3's own rebuildable folders below /data/smarton/fasth3 on exabox, one by one. v2: one sub-level (t1424/in) allowed.
# Runs on the exabox login node (no Slurm job). Removal rule of message id 5106: only our own files, no mount
# point inside, links are unlinked and never followed, no process or job uses the folder, only that folder.
B=/data/smarton/fasth3
L=$B/t2071-rm.log
now() { date -u +%FT%TZ; }
for N in "$@"; do
  case $N in "" | /* | */ | *..* | */*/* | .) echo "$(now) SKIP bad name [$N]" >> $L; continue ;; esac
  D=$B/$N
  if [ -L "$B/${N%%/*}" ] || [ -L "$D" ] || [ ! -d "$D" ]; then echo "$(now) SKIP $N: not a folder" >> $L; continue; fi
  s=$(find "$D" -xdev \( ! -user smarton -printf "FOREIGN %p\n" \) -o \( -type l -printf "LINK %p -> %l\n" \) 2>&1); r=$?
  nf=$(printf "%s\n" "$s" | grep -c "^FOREIGN ")
  nl=$(printf "%s\n" "$s" | grep -c "^LINK ")
  out=$(printf "%s\n" "$s" | grep "^LINK " | grep -- " -> /" | grep -v -- " -> /data/smarton/fasth3/")
  no=$(printf "%s" "$out" | grep -c .)
  m=$(grep -c " $D" /proc/mounts)
  p=$(ls -l /proc/[0-9]*/cwd /proc/[0-9]*/fd/* 2> /dev/null | grep -c "smarton/fasth3/$N")
  qo=$(timeout 60 squeue -h -o "%i %Z %o" 2> /dev/null); qr=$?
  q=$(printf "%s\n" "$qo" | grep -c "smarton/fasth3")
  echo "$(now) CHECK $N: find_rc=$r foreign=$nf links=$nl links_abs_outside=$no mounts=$m procs=$p squeue_rc=$qr slurm_refs=$q" >> $L
  printf "%s\n" "$out" | head -20 >> $L
  if [ $r = 0 ] && [ $nf = 0 ] && [ $m = 0 ] && [ $p = 0 ] && [ $qr = 0 ] && [ $q = 0 ]; then
    rm -rf --one-file-system "$D"; rc=$?
    echo "$(now) RM $N: rc=$rc left=$([ -e "$D" ] && echo yes || echo no) df: $(df -k /data | tail -1)" >> $L
  else
    echo "$(now) NOT REMOVED $N" >> $L
  fi
done
echo "$(now) DONE $*" >> $L
