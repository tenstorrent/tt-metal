#!/bin/bash
# t821: 10 s VBench of LightX2V d2 against dense on one of blx04's 4 scoring places (the exabox jobs 242129 and
# 242130 waited on nodes others hold): the three fast dimensions of all 20 clips first, then motion_smoothness.
# One clip after another through fasth3-score; a rerun resumes. Then the merged verdict (vbpart821.py).
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t821/vb
cd $P || exit 3
tt-project/harness/bin/fasth3-score --local --list $R/list.local; rc=$?
python_env/bin/python -I tt-project/t821/vbpart821.py $R
exit $rc
