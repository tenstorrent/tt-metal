ID=s-t2082-f1
TASK=t2082
CONFIG=s-t2082-f1
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t2082
ENV=/home/smarton/fasth3/data/t2082/kit/env2082.yaml
CMD=bash /home/smarton/fasth3/data/t2082/kit/jobF2082.sh f1 570 J:42,P:42,P:43,P:44,K:42
# blx04 reason: the HyperFlow 8 and Flash ref2va weights, job 432's inputs and task 2073's reader are on blx04 only; yyz2-c21u08 holds only Flash fl2va weights and takes no weight copy from the project host.
# blx04 due: 18:15
