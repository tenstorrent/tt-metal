ID=s-t2086-a1
TASK=t2086
CONFIG=s-t2086-a1
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t2086
ENV=/home/smarton/fasth3/data/t2086/kit/env2086.yaml
CMD=bash /home/smarton/fasth3/data/t2086/kit/job2086.sh a1 570 J:42,M:42,HM:42,MK:42,PM:42,PHK:42,PHM:42,PMK:42
# blx04 reason: the HyperFlow 8 and Flash ref2va weights, job 432's inputs and task 2073's reader are on blx04 only; yyz2-c21u08 holds only Flash fl2va weights and takes no weight copy from the project host; this task's controls are read against blx04 jobs 489 and 491 (same box, tree and weights).
# blx04 due: 20:15
