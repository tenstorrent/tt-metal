#!/bin/bash
# Check (a): does anything open name the data subfolder $1 (e.g. t990)?
# Required part: the records (spec, updates) and tN folders of the open tasks #1108 #1109 #1110 #1112,
# and every script under tt-project/harness/bin. Extra part (wider than the spec asks): the records of the
# other non-finished tasks, the open tasks' data folders (text files), worktree t1108-main (path mentions).
# Prints matching lines; last line "namecheck <name>: required=<n> extra=<n>". Read-only.
n=$1; S=${2:?dir with saved 'ttp task FastH3 show' outputs}
R=/home/smarton/fasth3/tt-metal/tt-project
re="(^|[^0-9A-Za-z_])${n}([^0-9]|\$)"
req=0; ext=0
for i in 1108 1109 1110 1112; do
  m=$(grep -nE "$re" "$S/$i.txt" | cut -c1-240); [ -z "$m" ] || { echo "[record #$i]"; echo "$m" | head -8; req=$((req+$(echo "$m" | wc -l))); }
  m=$(grep -rnIE --exclude-dir=__pycache__ "$re" "$R/t$i" 2>/dev/null | cut -c1-240); [ -z "$m" ] || { echo "[tt-project/t$i]"; echo "$m" | head -8; req=$((req+$(echo "$m" | wc -l))); }
done
m=$(grep -rnIE "$re" "$R/harness/bin" 2>/dev/null | cut -c1-240); [ -z "$m" ] || { echo "[harness/bin]"; echo "$m" | head -8; req=$((req+$(echo "$m" | wc -l))); }
for f in "$S"/other-*.txt; do
  m=$(grep -nE "data/${n}([^0-9]|\$)" "$f" | cut -c1-240); [ -z "$m" ] || { echo "[extra: record $(basename "$f" .txt)]"; echo "$m" | head -5; ext=$((ext+$(echo "$m" | wc -l))); }
done
for i in 1108 1109 1110 1112; do
  m=$(timeout 60 find /home/smarton/fasth3/data/t$i -maxdepth 4 -type f -size -1024k \( -name '*.sh' -o -name '*.py' -o -name '*.json' -o -name '*.env' -o -name '*.txt' -o -name '*.log' -o -name '*.md' -o -name '*.cfg' -o -name '*.yaml' \) -not -path '*/tree/*' -not -path '*/snap/*' -print0 2>/dev/null | xargs -0 -r grep -lIE "data/${n}([^0-9]|\$)" 2>/dev/null | head -5)
  [ -z "$m" ] || { echo "[extra: data/t$i text files]"; echo "$m"; ext=$((ext+$(echo "$m" | wc -l))); }
done
m=$(grep -rlIE --include='*.sh' --include='*.py' --include='*.env' --include='*.json' --include='*.txt' "fasth3/data/${n}([^0-9]|\$)" "$R/worktrees/t1108-main" 2>/dev/null | head -5)
[ -z "$m" ] || { echo "[extra: worktree t1108-main]"; echo "$m"; ext=$((ext+$(echo "$m" | wc -l))); }
echo "namecheck $n: required=$req extra=$ext"
