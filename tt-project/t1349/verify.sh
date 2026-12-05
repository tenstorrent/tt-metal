#!/bin/bash
# read-only: per target, type, files, files with link count over 1, newest file time (UTC), size
while read -r p; do
  [ -n "$p" ] || continue
  t=$(stat -c %F "$p" 2>/dev/null)
  n=$(find "$p" -xdev -type f | wc -l)
  h=$(find "$p" -xdev -type f -links +1 | wc -l)
  l=$(find "$p" -xdev -type l | wc -l)
  new=$(find "$p" -xdev -type f -printf '%T@ %TY-%Tm-%TdT%TH:%TM\n' | sort -n | tail -1 | cut -d' ' -f2)
  s=$(du -sx -BM "$p" | cut -f1)
  printf '%s\t%s\tfiles=%s\thardlinked=%s\tsymlinks=%s\tnewest=%s\t%s\n' "$p" "$t" "$n" "$h" "$l" "$new" "$s"
done < "$1"
