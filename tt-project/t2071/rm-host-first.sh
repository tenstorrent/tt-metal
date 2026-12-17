#!/bin/bash
# usage: t2071-rm.sh <folder name below /data/smarton/fasth3> [find timeout] [rm timeout]
# Runs the removal-rule check on exabox and removes only that folder when it passes.
N=$1; FT=${2:-90}; RT=${3:-200}
case $N in ""|*/*|.|..|*\ *|*\**) echo "bad name"; exit 2;; esac
REMOTE='D=/data/smarton/fasth3/'"$N"'
test -d "$D" && ! test -L "$D" || { echo "NODIR_OR_LINK $D"; exit 4; }
o=$(timeout '"$FT"' find "$D" -xdev ! -user smarton -print -quit); r1=$?
l=$(timeout '"$FT"' find "$D" -xdev -type l -printf "%p -> %l\n"); r2=$?
m=$(grep -c " $D" /proc/mounts)
p=$(ls -l /proc/[0-9]*/cwd /proc/[0-9]*/fd/* 2>/dev/null | grep -c "smarton/fasth3/'"$N"'")
q=$(timeout 20 squeue -h -o "%i %Z %o" 2>/dev/null | grep -c "smarton/fasth3")
echo "check $D: foreign=[$o] rc=$r1/$r2 nlinks=$(printf "%s" "$l" | grep -c .) mounts=$m procs=$p slurm_refs=$q"
printf "%s\n" "$l" | head -12
if [ -z "$o" ] && [ $r1 = 0 ] && [ $r2 = 0 ] && [ "$m" = 0 ] && [ "$p" = 0 ] && [ "$q" = 0 ]; then
  timeout '"$RT"' rm -rf --one-file-system "$D"; echo "rm_rc=$? left=$(test -e "$D" && echo yes || echo no)"
else echo "NOT REMOVED"; fi
timeout 20 df -k /data | tail -1'
exec timeout $((FT*2+RT+60)) ttp lock exabox -- tt-project/harness/bin/fasth3-exabox-conn ssh "$REMOTE"
