ID=s-t2087-s3
TASK=t2087
CONFIG=s-t2087-s3
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t2082
ENV=/home/smarton/fasth3/data/t2082/kit/env2082.yaml
CMD=bash /home/smarton/fasth3/data/t2082/kit/jobS2082.sh s3 570 J:42,P:42,Q1:42,Q2:42,Q3:42,Q4:42,Q5:42,Q4:43,Q1:43,Q3:43,Q5:43,Q2:43,Q4:44,Q1:44,Q3:44,Q5:44,Q2:44
# Task 2087 (continues task 2082): the two controls J and P first, then the five prompt arms Q1-Q5 on seed 42, then their seeds 43 and 44
# (the driver starts a clip only while it fits its 570 s; the tail of the list is the first to go).
# blx04 reason: the HyperFlow 8 weights, job 432's inputs and start noise and the reader's inputs are on blx04 only.
# blx04 due: 19:00
