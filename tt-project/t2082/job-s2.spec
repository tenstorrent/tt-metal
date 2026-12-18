ID=s-t2082-s2
TASK=t2082
CONFIG=s-t2082-s2
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t2082
ENV=/home/smarton/fasth3/data/t2082/kit/env2082.yaml
CMD=bash /home/smarton/fasth3/data/t2082/kit/jobS2082.sh s2 570 K:42,P:42,L:42,E:42,Kp:42,Kl:42,Ke:42,V:42,J:42,P:43,L:43,E:43,P:44,L:44,E:44,N:42
# blx04 reason: the HyperFlow 8 and Flash ref2va weights, job 432's inputs and task 2073's reader are on blx04 only; yyz2-c21u08 holds only Flash fl2va weights and takes no weight copy from the project host.
# blx04 due: 18:15
