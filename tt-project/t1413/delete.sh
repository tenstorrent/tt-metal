#!/bin/bash
# deletes from explicit list, one task folder at a time, low priority; rechecks age (>6 h) and extension
T=/home/smarton/fasth3/tt-metal/tt-project/t1413
D=/home/smarton/fasth3/data
cd "${D:?}" || exit 1
tr '\0' '\n' < "${T:?}/delete.list" | cut -d/ -f1 | sort -u > "$T/folders.txt"
: > "$T/deleted.log"
while read -r f; do
  : "${f:?}"
  grep -z "^$f/" "$T/delete.list" | tr '\0' '\n' > /dev/null
  tr '\0' '\n' < "$T/delete.list" | grep "^$f/" | while IFS= read -r p; do
    case "$p" in *.yuv|*.y4m|*.rgb|*.raw) ;; *) continue;; esac
    [ -f "$p" ] && [ -z "$(find "$p" -mmin -360 -print -quit)" ] && printf '%s\0' "$p"
  done > "$T/list.$f"
  bytes=$(xargs -0 -a "$T/list.$f" -r stat -c %s 2>/dev/null | awk '{s+=$1}END{print s+0}')
  xargs -0 -a "$T/list.$f" -r nice -n 19 ionice -c3 rm -f --
  echo -e "$f\t$(tr -cd '\0' < "$T/list.$f" | wc -c) files\t$bytes bytes" >> "$T/deleted.log"
done < "$T/folders.txt"
echo DONE >> "$T/deleted.log"
