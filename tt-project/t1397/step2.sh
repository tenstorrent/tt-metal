#!/bin/bash
set -u
cd /home/smarton/fasth3/tt-metal
bash tt-project/t1397/enc2.sh
bash tt-project/t1397/rows2.sh $1
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python3 -I tt-project/t1397/ftypes.py tt-project/t1397/clips-all.txt tt-project/t1397/frame-types.txt
