ID=erosmax-t1984-j1-1
TASK=t1984
CONFIG=erosmax-t1984-j1-1
TIMEOUT=590
WORKDIR=/home/smarton/fasth3/data/t1984
ENV=/home/smarton/fasth3/data/t1984/job/env1984.yaml
CMD=bash /home/smarton/fasth3/data/t1984/job/run1984.sh 560 j1-1
# blx04 reason: the default-path device check of a landing on ltx-rt needs ErosMax weights and the tree's kernel cache, which only blx04 holds for FastH3; ErosMax is not staged on the broker box.
# blx04 due: 11:15
