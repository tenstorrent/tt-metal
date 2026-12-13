ID=audioref-t1722-cut
TASK=t1722
CONFIG=audioref-t1722-cut
TIMEOUT=300
WORKDIR=/home/smarton/fasth3/data/t1722
ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml
CMD=bash /home/smarton/fasth3/data/t1722/job/run1722b.sh 280 cut /home/smarton/fasth3/data/t1722/stage/tree-8d33cd20d602 pair1
# blx04 reason: f201's gate is closed (its serving worker holds the box, gate1597 BUSY at 18:46 PST 12-12) and no other guest box holds the ref2va files.
