#!/bin/bash
# t821, run when wait821b.sh passes: write the 10 s VBench table (dense against d2, the local scores) where the
# sheet reads it, then rebuild the sheet page. Changes no code and starts no scoring.
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t821/vb
out=/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt
cd $P || exit 3
python_env/bin/python -I tt-project/t821/vbpart821.py $R > $out.tmp || exit 1
mv -f $out.tmp $out
tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t821/sheet821.py page > /home/smarton/fasth3/data/t821/finish821.log 2>&1
