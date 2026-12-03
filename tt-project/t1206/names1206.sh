#!/bin/bash
# t1206: who names a data folder token (e.g. "t1165") among the tasks' script folders, worktrees and the data
# folders of open tasks, and which symlinks under the data folder resolve into it. Read only.
# Usage: names1206.sh <out dir with open-ids.txt> <token> [<token>...]
# Writes <out dir>/names-<token>.txt: "<open|term|open-data>\t<task id>\t<file>" and
# <out dir>/links-<token>.txt: "<link>\t<target>"; links-all.tsv holds every symlink read.
D=/home/smarton/fasth3/data
P=/home/smarton/fasth3/tt-metal/tt-project
O=${1:?out dir}; shift
open=" $(awk '{print $1}' "$O/open-ids.txt" | tr '\n' ' ')"
alt=$(printf '%s|' "$@"); alt=${alt%|}
re="(^|[^0-9A-Za-z])($alt)([^0-9]|\$)"
: > "$O/files.raw"; : > "$O/names.err"
# 1. script folders of every task (tt-project/t*/) and each worktree's own tt-project/t<id>*/ and NOTES.md
for d in "$P"/t[0-9]*; do
  [ -d "$d" ] || continue
  id=${d##*/t}; id=${id%%[!0-9]*}
  case "$open" in *" $id "*) st=open;; *) st=term;; esac
  timeout 120 grep -rIlE "$re" "$d" --exclude-dir=.git 2>/dev/null | sed "s|^|$st\t$id\t|" >> "$O/files.raw"
  [ "${PIPESTATUS[0]}" = 124 ] && echo "GREP-TIMEOUT $d" >> "$O/names.err"
done
for d in "$P"/worktrees/*; do
  [ -d "$d" ] || continue
  id=${d##*/t}; id=${id%%[!0-9]*}
  case "$open" in *" $id "*) st=open;; *) st=term;; esac
  for s in "$d"/tt-project/t"$id"* "$d/NOTES.md"; do
    [ -e "$s" ] || continue
    timeout 120 grep -rIlE "$re" "$s" --exclude-dir=.git 2>/dev/null | sed "s|^|$st\t$id\t|" >> "$O/files.raw"
  done
done
# 2. small text files (under 1 MB, depth 3) in the data folders of open tasks
for id in $open; do
  [ -d "$D/t$id" ] || continue
  timeout 120 find "$D/t$id" -xdev -maxdepth 3 -type f -size -1024k \( -name '*.sh' -o -name '*.env' -o -name '*.json' -o -name '*.txt' -o -name '*.md' -o -name '*.py' -o -name '*.spec' -o -name '*.log' -o -name '*.tsv' \) -print0 2>/dev/null \
    | xargs -0 -r grep -IlE "$re" 2>/dev/null | sed "s|^|open-data\t$id\t|" >> "$O/files.raw"
done
for tok in "$@"; do
  : > "$O/names-$tok.txt"
  while IFS=$'\t' read -r st id f; do
    grep -qIE "(^|[^0-9A-Za-z])$tok([^0-9]|\$)" "$f" 2>/dev/null && printf '%s\t%s\t%s\n' "$st" "$id" "$f" >> "$O/names-$tok.txt"
  done < "$O/files.raw"
done
# 3. every symlink in the data folder (depth 6), once; then the ones that resolve into each token's folder
: > "$O/links-all.tsv"
for t in "$D"/* "$D"/.[!.]*; do
  [ -e "$t" ] || [ -L "$t" ] || continue
  if [ -L "$t" ]; then printf '%s\t%s\n' "$t" "$(readlink -m "$t")" >> "$O/links-all.tsv"; continue; fi
  [ -d "$t" ] || continue
  timeout 120 find "$t" -xdev -maxdepth 6 -type l -print 2>/dev/null | while read -r p; do
    printf '%s\t%s\n' "$p" "$(readlink -m "$p")"
  done >> "$O/links-all.tsv"
  [ "${PIPESTATUS[0]}" = 124 ] && echo "FIND-TIMEOUT $t" >> "$O/names.err"
done
for tok in "$@"; do
  awk -F'\t' -v a="$D/$tok" 'index($2, a "/") == 1 || $2 == a' "$O/links-all.tsv" | grep -v "^$D/$tok/" > "$O/links-$tok.txt"
done
TZ=America/Los_Angeles date '+%m-%d %H:%M:%S %Z' > "$O/names.done"
