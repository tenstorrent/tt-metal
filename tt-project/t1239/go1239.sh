#!/bin/bash
# go1239.sh: task #1239's two arms on blx04's broker, one after the other: arm A (s3.de; its first job builds the
# Sulphur 3 transformer leaf both arms share), then arm M (s3.lm). chain1239.sh counts every *.ran file here against
# the task's 3 jobs. If arm A's chain never got a job in (disk room never came), arm M is not tried: it needs the same leaf.
D=$(cd "$(dirname "$0")" && pwd)
jobs_ran() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
a=0; bash $D/chain1239.sh c1239a s3.de ex4s-10-f49-de-s44 - 2 || a=$?
m=skipped; left=$((3 - $(jobs_ran)))
if [ -s $D/c1239a.ran ] && [ $left -ge 1 ]; then m=0; bash $D/chain1239.sh c1239m s3.lm ex4s-10-f49-lm-s44 - $left || m=$?; fi
echo "go1239 ended $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'): chain A rc $a ($(cat $D/c1239a.done 2>/dev/null)), chain M $m ($(cat $D/c1239m.done 2>/dev/null)), jobs $(jobs_ran)" | tee $D/go1239.done
