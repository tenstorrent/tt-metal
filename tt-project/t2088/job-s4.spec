ID=s-t2088-s4
TASK=t2088
CONFIG=s-t2088-s4
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t2082
ENV=/home/smarton/fasth3/data/t2082/kit/env2082.yaml
CMD=bash /home/smarton/fasth3/data/t2082/kit/jobS2082.sh s4 570 J:42,P:42,Q4:42,R1:42,R2:42,R3:42,R1:43,R2:43,R3:43,R1:44,R2:44,R3:44,Q2:44,Q5:44,R1m:42
# Task 2088: HyperFlow 8 on job 432's pictures and voice.wav, one model load; controls J, P, Q4 (seed 42), arms R1, R2,
# R3 (seeds 42-44: arm Q4's prompt with one thing changed toward arm Q3's), then Q2 and Q5 at seed 44 and R1m (seed 42)
# while time is left. The driver starts a clip only while it fits; a clip on disk is skipped.
# blx04 reason: the HyperFlow 8 weights, job 432's inputs, job 494's controls and task 2073's reader are on blx04 only; yyz2-c21u08 holds no HyperFlow 8 weights and takes no weight copy from the project host
# blx04 due: 20:45
