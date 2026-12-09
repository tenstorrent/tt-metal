#!/bin/bash
# t1658: move the ported candidates (port1658.py's output and the patched drivers, in <dir>) into their task folders and
# commit each pair, one commit a body. A body goes in only after its full dry cases passed on that exact file (the dry
# log's sha256 line, 7 case lines and "all ok"); arm1526d.sh has no dry harness: static check and bash -n only.
# Safe to run twice. Run: bash tt-project/t1658/land1658.sh <dry log> <n>... [--wait <rc file of the dry job>]
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; O=/tmp/t1658/out; LOG=${1:?dry log}; shift; rc=0
land() {  # land <n> <body under tt-project> <driver under tt-project>
  local n=$1 b=$2 d=$3 ob=$O/${2##*/} od=$O/${3##*/} how s p t
  if cmp -s $ob $P/$b && cmp -s $od $P/$d && git -C $R diff --quiet HEAD -- tt-project/$b tt-project/$d; then echo "LAND: $n is in already"; return 0; fi
  bash -n $ob && grep -q T1205_STOP_FILE $ob && grep -q T1205_STOP_FILE $od && ! grep -qE "trap 'true' TERM|timeout +-|kill +-(9|KILL)" $ob \
    || { echo "LAND: miss $n the candidate fails its static check"; rc=1; return 1; }
  if [ $n = 1526d ]; then how="static check and bash -n only (no dry harness for this body)"
  else
    s=$(sha256sum < $ob | cut -c1-12)
    grep -qF "DRY: $n body $ob sha256 $s" $LOG && grep -qxF "DRY: $n all ok" $LOG && [ "$(grep -cE "^DRY: ok $n [A-G] rc" $LOG)" = 7 ] \
      || { echo "LAND: miss $n no full dry pass of body $s in $LOG"; rc=1; return 1; }
    how="dry cases 7 of 7 pass on this body (t1649/dry1649.sh $n, sha256 $s)"
  fi
  for p in $b $d; do t=$P/${p%/*}/.${p##*/}.t1658; cp $O/${p##*/} $t && chmod --reference=$P/$p $t && mv -f $t $P/$p || { echo "LAND: miss $n the move of $p"; rc=1; return 1; }; done
  (cd $R && $P/harness/bin/tp-commit "tt-project: t1658 the stop path of 610bb9728a6a in $b and $d (stop file first, SIGTERM at 4 s, no SIGKILL): $how

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/$b tt-project/$d) | tail -n 1 | cut -c1-200 || { rc=1; return 1; }
  echo "LAND: $n in"
}
for n in "$@"; do case $n in
  --wait) i=0; while [ ! -s "${@: -1}" ] && [ $i -lt 120 ]; do sleep 20; i=$((i + 1)); done ;;
  1597) land 1597 t1597/job1597.sh t1597/drive_flash1597.py ;;
  1591) land 1591 t1591/job1591.sh t1591/drive1591.py ;;
  1612) land 1612 t1612/job1612.sh t1612/drive1612.py ;;
  1637) land 1637 t1637/job1637.sh t1637/drive1637.py ;;
  1526d) land 1526d t1526/arm1526d.sh t1526/drive_flash1526.py ;;
esac; done
echo "LANDALL rc $rc"; exit $rc
