#!/bin/bash
# t701: stage the built tree, the venv, the task folder and the job data folder on blx06 at the same
# absolute paths. CPU and disk only. The weight cache is a hardlink copy of t697's (the cache writer
# stages and renames, so t697's files are never written through the links).
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t701; D=$P/tt-project/t701; R=/home/smarton/fasth3/data/t701
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
C=$(cat $D/COMMIT)
[ "$(git -C $W rev-parse --short=11 HEAD)" = "$C" ] && git -C $W diff --quiet HEAD || { echo "worktree is not clean at $C"; exit 1; }
$S g14blx06 "mkdir -p $P/tt-project/worktrees $D $R/tmp $R/jit $R/dit_cache"
for a in base:$C~1 new:$C; do # the three files the change touches, at each arm's commit
  l=$D/arm/${a%%:*}.sha256; : > $l.tmp
  for f in models/tt_dit/utils/tracing.py models/tt_dit/pipelines/minimax_h3/packing.py models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py; do
    mkdir -p $D/arm/${a%%:*}/$(dirname $f)
    git -C $W show ${a##*:}:$f > $D/arm/${a%%:*}/$f
    echo "$(sha256sum < $D/arm/${a%%:*}/$f | cut -d' ' -f1)  $f" >> $l.tmp
  done
  mv $l.tmp $l
done
if [ "${1:-all}" = all ]; then
  ionice -c3 nice -n 19 rsync -a --delete --exclude=.git --exclude=__pycache__ -e "$S" $W/ g14blx06:$W/
  ionice -c3 nice -n 19 rsync -a --exclude=__pycache__ -e "$S" $P/python_env/ g14blx06:$P/python_env/
  $S g14blx06 "[ -e $R/dit_cache/eros ] || cp -al /home/smarton/fasth3/data/t697/dit_cache/eros $R/dit_cache/eros"
fi
rsync -a --delete --exclude='chain701.*' --exclude='*.done' --exclude='*.log' -e "$S" $D/ g14blx06:$D/
$S g14blx06 "echo $C > $W/T701_COMMIT; df -h /home | tail -1; ls -la $W/build/lib/_ttnncpp.so $W/ttnn/ttnn/_ttnn.so | cut -c1-200; $P/python_env/bin/python -V; cat $W/T701_COMMIT; cd $W && sha256sum -c --quiet $D/arm/new.sha256 && echo arm-new-ok; du -sh $W $R/dit_cache 2>/dev/null"
echo staged
