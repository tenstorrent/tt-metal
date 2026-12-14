#!/bin/bash
# t1870: the rest of the seeds reads after the seed-44 export: rows of seed 44 on the box, the pull, the fair flicker of
# seeds 43 and 44, the likeness of every clip on blx04, the table. Each step's rc in the log; stops at the first failure.
C=/home/smarton/fasth3/tt-metal/tt-project/t1870; P=/home/smarton/fasth3/data/flash-fl-voice-packet
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
$TTP lock --cpu yyz2-d30u08 -- env T1870_SEED=44 T1870_ARMS=v6s44,t6s44,v4s44,t4s44 bash $C/judge1870.sh rows || exit $?
bash $C/reads1870s.sh pull || exit $?
bash $C/reads1870s.sh flick "43 44" || exit $?
bash $C/reads1870s.sh voice || exit $?
python3 -I $C/rows1870s.py $P > $P/reads/rows-seeds.txt || exit $?
echo "reads44: done"
