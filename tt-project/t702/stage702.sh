#!/bin/bash
# t702: stage the built tree, the venv, the task folder and the cases on blx06 at the same absolute paths. CPU and disk only.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; D=$P/tt-project/t702; R=/home/smarton/fasth3/data/t702
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
cp $D/COMMIT $W/T702_COMMIT
$S g14blx06 "mkdir -p $P/tt-project/worktrees $D $R/tmp $R/cases"
if [ "${1:-all}" = all ]; then
  ionice -c3 nice -n 19 rsync -a --delete --exclude=.git --exclude=__pycache__ -e "$S" $W/ g14blx06:$W/
  ionice -c3 nice -n 19 rsync -a --delete --exclude=__pycache__ -e "$S" $P/python_env/ g14blx06:$P/python_env/
fi
rsync -a --exclude='chain702.*' --exclude='*.done' -e "$S" $D/ g14blx06:$D/
rsync -a -e "$S" $R/cases/ g14blx06:$R/cases/
$S g14blx06 "df -h /home | tail -1; ls -la $W/build_Release/lib/_ttnncpp.so $W/ttnn/ttnn/_ttnn.so | cut -c1-200; $P/python_env/bin/python -V; cat $W/T702_COMMIT; ls $R/cases"
echo staged
