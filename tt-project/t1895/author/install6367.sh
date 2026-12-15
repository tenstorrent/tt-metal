#!/bin/bash
# install6367.sh HOST: puts this folder's ref1517.py and job1895a.sh (order 6367: --loop-threads / LOOP_THREADS) into
# the rig's bin/ on HOST the way order 6316's were (copy to .new, hash check, backup *.pre6367, chmod --reference, mv,
# the two MANIFEST.sha256 lines by temp file and mv; MANIFEST.sha256.pre6367 is the old list). A running render has
# its script loaded already and is not touched. Host files only, no token, no chip access.
set -euo pipefail
H=$1; X=$(cd "$(dirname "$0")" && pwd); T=/mnt/raid/smarton/fasth3-t1895
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
a=$(sha256sum < $X/ref1517.py | cut -d' ' -f1); b=$(sha256sum < $X/job1895a.sh | cut -d' ' -f1)
scp -q -o BatchMode=yes -o ConnectTimeout=12 $X/ref1517.py $H:$T/bin/ref1517.py.new
scp -q -o BatchMode=yes -o ConnectTimeout=12 $X/job1895a.sh $H:$T/bin/job1895a.sh.new
$SSH $H "set -eu; cd $T
  [ \"\$(sha256sum < bin/ref1517.py.new | cut -d' ' -f1)\" = $a ] && [ \"\$(sha256sum < bin/job1895a.sh.new | cut -d' ' -f1)\" = $b ]
  for f in ref1517.py job1895a.sh; do
    [ -e bin/\$f.pre6367 ] || cp -p bin/\$f bin/\$f.pre6367
    chmod --reference=bin/\$f bin/\$f.new; mv bin/\$f.new bin/\$f
  done
  [ -e MANIFEST.sha256.pre6367 ] || cp -p MANIFEST.sha256 MANIFEST.sha256.pre6367
  awk -v a=$a -v b=$b '\$2 == \"./bin/ref1517.py\" { print a \"  \" \$2; next } \$2 == \"./bin/job1895a.sh\" { print b \"  \" \$2; next } { print }' MANIFEST.sha256 > MANIFEST.sha256.tmp6367
  [ \"\$(wc -l < MANIFEST.sha256.tmp6367)\" = \"\$(wc -l < MANIFEST.sha256)\" ]
  mv MANIFEST.sha256.tmp6367 MANIFEST.sha256
  grep -E ' ./bin/' MANIFEST.sha256 | sha256sum -c --quiet - && echo \"installed on \$(hostname -s): bin lines check, ref1517.py ${a:0:12} job1895a.sh ${b:0:12}; changed lines: \$(diff MANIFEST.sha256.pre6367 MANIFEST.sha256 | grep -c '^>')\""
