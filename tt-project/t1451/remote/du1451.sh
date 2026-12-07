#!/bin/bash
# du1451.sh <out file>: sizes (MiB) of FastH3's folders under /data/smarton/fasth3, one line per folder with its
# last change, for the note "ROWS lane exabox disk". Read-only; the file server is slow, so it runs niced in the
# background at the login node, each folder under its own timeout ("timeout" in the size column = not known).
F=/data/smarton/fasth3; O=${1:?out file}
: > "$O.part"
one() { local s; s=$(timeout ${2:-600} du -sx --block-size=1M "$1" 2>/dev/null | cut -f1)
  echo "${s:-timeout} $(stat -c %y "$1" 2>/dev/null | cut -c1-16 | tr ' ' T) $1" >> "$O.part"; }
for d in $F/trees/* $F/jit/* $F/dit_cache/* $F/dit_cache/all/minimax-h3/* $F/models/* $F/t[0-9]* $F/python_env $F/bin $F/nodes $F/score* $F/vbench* $F/hf* $F/ref* $F/cpu*; do
  [ -e "$d" ] || continue; one "$d"
done
one $F/runs 1500
n=0; for d in $(ls -t $F/runs | tail -n +1); do n=$((n + 1)); done; echo "runs_count $n" >> "$O.part"
ls -A $F | tr '\n' ' ' | sed 's/^/top: /' >> "$O.part"; echo >> "$O.part"
echo "END $(date -u +%FT%TZ)" >> "$O.part"
mv "$O.part" "$O"
