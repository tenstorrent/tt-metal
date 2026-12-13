#!/bin/bash
# FastH3 task 1731, blx04 side, read only: may a FastH3 device job start on yyz2-d35u02 now?
#   gate1731.sh        exit 0 free; 1 not now (one constant line; the reads go to $D/gate.log)
#   gate1731.sh quad   exit 0 when another project holds or wants the box now (the lane ends its running job on it)
# Since about 21:56 PST 12-12 the machine entry is shared by all projects (one set of `ttp lock yyz2-d35u02` slots for
# Quad and FastH3; asked for in note 46f61e8d1ef1ec9c). While it is shared the lock is what decides (coordinator update
# 21:52 PST 12-12: the job queues on the lock, a waiting job is what makes Quad's soak 15777 yield; its first step on
# the box is job1731.sh's own look that no process of anyone works there): the gate then reads only occupancy and the
# box's reach, and `quad` answers yes for a holder or waiter of another project other than Quad's soak 15777 (a Quad
# test that starts: we leave). Should the entry lose its shared mark, the lock FastH3 sees says nothing about Quad:
# then Quad's hold in the activity lines, a busy box-status row and the processes on the box block, and a busy row
# counts unless a model run that read Quad's word wrote $D/QUAD_FREE (line 1: the row's `updated` stamp it saw).
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02
D=/home/smarton/fasth3/data/t1731; TTP=$P/harness/bin/ttp; QS=/home/smarton/quad/results/yyz2-803/box-status.tsv
mkdir -p $D; why=""
log() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" >> $D/gate.log; }
R=$(awk -F'\t' '$1 == "d35u02" { print $2 " " $3 " " $4 " until " $5 }' $QS 2> /dev/null | head -n 1)
S=$(awk -F'\t' '$1 == "d35u02" { print $7 }' $QS 2> /dev/null | head -n 1)
rowbusy() { case $R in busy*) [ -s $D/QUAD_FREE ] && [ "$(head -n 1 $D/QUAD_FREE)" = "$S" ] && return 1; return 0 ;; esac; return 1; }
shared() { timeout 20 $TTP machines list 2> /dev/null | grep -a "^$BOX " | grep -aq "(shared by all projects: $BOX)"; }
act() { timeout 30 $TTP machines activity $BOX 2> /dev/null | grep -aE "^ *(holds|waits|lock) $BOX:" | grep -aE 'still running|^ *holds|^ *waits'; }
if shared; then SH=1; else SH=; fi
if [ "${1:-}" = quad ]; then
  A=$(act | grep -av 'FastH3 task #1731' | { if [ -n "$SH" ]; then grep -av 'Quad task #15777'; else cat; fi; } | head -n 1)
  [ -n "$A" ] && { log "quad: activity ($(echo "$A" | cut -c1-120))"; exit 0; }
  [ -z "$SH" ] && rowbusy && { log "quad: lock not shared and row busy ($R, updated $S)"; exit 0; }
  exit 1
fi
timeout 30 $TTP occupancy $BOX --step test > /dev/null 2>&1 || why="$why occupancy"
if [ -n "$SH" ]; then
  timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX true > /dev/null 2>&1 || why="$why no-ssh"
else
  timeout 20 $TTP lock --probe $BOX > /dev/null 2>&1 || why="$why lock"
  A=$(act | head -n 3)
  [ -z "$A" ] || why="$why activity($(echo "$A" | head -n 1 | cut -c1-90))"
  rowbusy && why="$why not-shared quad-row($R, updated $S)"
  H=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX $T/bin/job1731.sh holders 2>&1 | head -n 1)
  case $H in "holders: none") ;; *) why="$why holders($(echo "$H" | head -n 1 | cut -c1-90))" ;; esac
fi
if [ -z "$why" ]; then log "free to queue on the lock (shared: ${SH:-no}; quad row: ${R:-none}, updated ${S:-none})"; echo "gate1731: $BOX is free for a FastH3 device job"; exit 0; fi
log "not now:$why"
echo "gate1731: waiting, $BOX is held or wanted by another project (reads in $D/gate.log)"; exit 1
