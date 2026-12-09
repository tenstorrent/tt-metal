#!/bin/bash
# vb1581.sh list <file> | table: task 1573's vb1573.py on this task's two arms (D dense first, P Sol tau 1.25).
# The scoring itself is fasth3-score's (never on blx04): fasth3-score --list <file>.
set -eu
cd /home/smarton/fasth3/tt-metal
ROOT=/home/smarton/fasth3/data/t1581
P=$ROOT/post/vb1581
mkdir -p "$P"
[ -e "$P/m" ] || ln -s ../flashsol125-vs-flashq256_10 "$P/m"
export T1526_ROOT=$ROOT QUAL_PAIRS=$P T1573_TOKEN=ex4s-n243-f6-e T1573_ARMS=D:flashq256_10:0,P:flashsol125:0
exec /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1573/vb1573.py "$@"
