#!/bin/bash
# t697: stage the built tree, the venv and the task folder on blx06 at the same absolute paths. CPU and disk only.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t697; D=$P/tt-project/t697
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
cp $D/COMMIT $W/T697_COMMIT
$S g14blx06 "mkdir -p $P/tt-project/worktrees $D /home/smarton/fasth3/data/t697/tmp"
if [ "${1:-all}" = all ]; then
  ionice -c3 nice -n 19 rsync -a --delete --exclude=.git --exclude=__pycache__ -e "$S" $W/ g14blx06:$W/
  ionice -c3 nice -n 19 rsync -a --delete --exclude=__pycache__ -e "$S" $P/python_env/ g14blx06:$P/python_env/
fi
rsync -a --exclude='chain697.*' --exclude='*.done' -e "$S" $D/ g14blx06:$D/
$S g14blx06 "df -h /home | tail -1; ls -la $W/build/lib/_ttnncpp.so $W/ttnn/ttnn/_ttnn.so | cut -c1-200; $P/python_env/bin/python -V; cat $W/T697_COMMIT; du -sh $W $P/python_env 2>/dev/null"
echo staged
