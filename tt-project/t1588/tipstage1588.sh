#!/bin/bash
# t1588, blx04 side: sends a second build and its tree to yyz2-d30u08, for jobs at a head whose ttnn or tt_metal differ
# from build-f1d42f712847 (the ltx-rt tip after a29b7b89691c). CPU and disk only: no device, no lock, nice 19.
# Usage: ttp detach tipstage1588 --idle-ok "an rsync" -- tt-project/t1588/tipstage1588.sh <commit> <build key>
# The build is a finished fasth3-build folder of blx04 (/home/smarton/fasth3/data/builds/<key>, read only here).
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
C=$(git -C /home/smarton/fasth3/tt-metal rev-parse --verify "${1:?commit}^{commit}"); K=${2:?build key}
say() { echo "tipstage1588 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
say "small stage again (the job and box scripts that know a tree's own build)"; $P/t1588/stage1588.sh small
say "build $K"; $P/t1588/stage1588.sh build $K
say "tree ${C:0:12}"; $P/t1588/stage1588.sh tree $C $K
say "import check"; ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "$T/bin/box1588.sh check tree-${C:0:12} $K"
ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "test -e $T/DONE-check-$K && printf 'T1588_BUILD=1\nT1588_TREE=tree-${C:0:12}\n' > $T/tasks/tip-$K.env.new && mv $T/tasks/tip-$K.env.new $T/tasks/tip-$K.env && cat $T/tree-${C:0:12}/COMMIT"
say "TIP_STAGED tree-${C:0:12} on build-$K (env file tasks/tip-$K.env: the leaf writer on and this tree)"
