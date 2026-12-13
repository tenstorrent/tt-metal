ID=audioref-t1725-devtest
TASK=t1725
CONFIG=audioref-t1725-devtest
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t1722
ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml
CMD=bash /home/smarton/fasth3/data/t1722/job/run1725.sh 570
# blx04 reason: f201 is the only guest box with the ref2va files and is under the serving project's update tonight (coordinator update 19:25 PST 12-12).
# Time: unmeasured, so the limit stays at 600 s (body 570 s): two encoder builds and two encodes; the three-build test beside it takes about 8 min.
