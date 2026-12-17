#!/bin/bash
# task 2026: read-only look inside FastH3's lane folder on yyz2-c21u08 (file kinds of the candidates, references, cache dates).
L=/mnt/raid/smarton/fasth3-c21u08
cd "$L" || exit 2
echo "== top-level files"; find . -xdev -maxdepth 1 ! -type d -printf '%f %s %TY-%Tm-%Td %TH:%TM\n' | head -30
echo "== kinds (MiB by extension) per candidate"
for d in out/t1713-m2 out/t1713-l4 out/t1713-padw out/t1713-rungb out/t1713-floor out/t1713-pad out/t1713-rung out/t1742-h1 out/u1637 out/pe1637 out/pt1637 \
  out/flashoff-t1630-sc1 out/flashon-t1630-sc1 out/flashon-t1603-x10 out/flashoff-t1603-x10 out/flashon-t1603-p10 out/flashon-t1603-w10 out/t924l out/flashld-f1d out/generated t1823/out t1693/out; do
  echo "$d: $(find "$d" -xdev -type f -printf '%s %f\n' | awk '{n=split($2,a,"."); e=(n>1)?a[n]:"none"; s[e]+=$1; c[e]++} END {for (e in s) printf "%s=%dM/%d ", e, s[e]/1048576, c[e]}')"
done
echo "== lane kit files that name an old tree"
grep -rl -E 'tree-(29a433ebbce3|4d95a9387816|77a54c85f2b5|b3c81d4fdda5|e6b750851e27|0d5718737a0f|6922546cce57|606bbb2b9876)' --include='*.env' --include='*.sh' --include='*.py' --include='*.txt' \
  tasks bin jobs in quiet t1971 t1998 t2003 t2019 t2022 t1999 t2010 t1758 2> /dev/null | head -20
ls -d READY* HOLD* KEEP* 2> /dev/null
echo "== device caches: dir mtime, newest file mtime and atime"
for c in cache/dit/minimax-h3/*/ cache/jit/*/ t1758/cache/jit models/*/ models/minimax-h3/*/; do
  nm=$(find "$c" -xdev -type f -printf '%T@\n' 2> /dev/null | sort -n | tail -1 | cut -d. -f1)
  na=$(find "$c" -xdev -type f -printf '%A@\n' 2> /dev/null | sort -n | tail -1 | cut -d. -f1)
  echo "$c dir=$(date -r "$c" '+%m-%d %H:%M') newest_m=$(date -d @"${nm:-0}" '+%m-%d %H:%M') newest_a=$(date -d @"${na:-0}" '+%m-%d %H:%M')"
done
echo "== now $(date '+%m-%d %H:%M %Z'); mount opts: $(findmnt -rn -o OPTIONS /mnt/raid | cut -c1-80)"
df -B1M --output=avail /mnt/raid | tail -1
