#!/bin/bash
# t1593: what a light wake reads once the tip chain (tip1593b of run 6098) has ended. Read only: no device, no lock.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6098; D=/home/smarton/fasth3/data/t1593
echo "rc $(cat $R/tip1593b.rc 2> /dev/null || echo 'none yet') (0 READY amended; 8 tip clip bytes differ from the proof clip; 3 inputs or ssh; 4 no importing build; 5 job failed; 6 no record; 7 READY not sent)"
tail -n 5 $R/tip1593b.log | cut -c1-300
grep -aE '^(CMP|ROW) ' $D/CMP-tip.txt 2> /dev/null | cut -c1-500
ssh -o BatchMode=yes -o ConnectTimeout=15 yyz2-c21u08 'cd /mnt/raid/smarton/fasth3-c21u08 && ls DONE-build-a29b7b89691c DONE-check-a29b7b89691c 2>&1 | tr "\n" " "; sha256sum READY | cut -c1-16; grep -n "build-a29b7b89691c" READY | cut -c1-260' 2>&1 | cut -c1-600
echo "the chat text of run 6098 to amend (its tip paragraph): $R/result.json (.message); notes: tt-project/t1593/NOTES.md, Next steps"
echo "the follow-up 'yyz2-c21u08: warm seconds row of the proof clip at host load 16 or under' was given in run 6098's hand-off: give it again only if no task has that title"
