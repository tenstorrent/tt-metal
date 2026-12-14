#!/bin/bash
# t1809: jobs 3 and 4 of the split, one after the other (the sender refuses a send after its close time).
S=/home/smarton/fasth3/tt-metal/tt-project/t1809/send1809.sh
bash $S send t1809-j3 tree-13e7d49f9579 b c4 a4 b79; echo "j3 rc=$?"
bash $S send t1809-j4 tree-01eb7c1234e5 c cs a c4; echo "j4 rc=$?"
