#!/bin/bash
# task 1764: one step on the lane yyz2-c21u08, run by chain1764.sh under the box lock (`ttp lock yyz2-c21u08 --`).
#   send1764.sh cold <marker>   stage the kit (seconds, idempotent), check the room, then the cold v1.2 job (builds its fold)
#   send1764.sh ab2 <marker>    the clips ab left open: v1.2 10 s, then v1.3 5 s and v1.2 5 s, one process each, one job
#   send1764.sh ab <marker>     both arms from the same noise in one job: 10 s seeds 42, 43 and 5 s seeds 42, 43
# <marker> is touched once the lock is ours. Exit: the job's code; 0 with "FOLD-WHOLE" when cold has nothing to build;
# 3 staging failed or too little room (under 80 G before the fold is built, under 12 G before the arms).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
N=${1:?cold or ab}; M=${2:?marker}; touch "$M"
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; L=$T/t1764
SO="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
rsh() { ssh -n $SO $BOX "$@"; }
E=served-3dba04a274bc-a29b7b89691c.env; EB=served-3dba04a274bc-a29b7b89691c-build.env
FOLD=$T/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0
P1=wlows-n243-f4-a-s42,lows-n243-f4-a-s42
P2=wlows-n243-f4-a-s42,lows-n243-f4-a-s42,lows-n243-f4-a-s43,wlows-n124-f4-a-s42,lows-n124-f4-a-s42,lows-n124-f4-a-s43
F=/home/smarton/fasth3/data/t1065/frames
if [ $N = cold ]; then
  S=/home/smarton/fasth3/data/adapter-v12-scene2/stage/t1764; mkdir -p $S/frames || exit 3
  K=tt-project/t1764
  cp $K/drive1764.py $S/drive1712.py && cp $K/job1764.sh $K/both1764.sh $K/cases1764.json $K/room1764.sh $K/rd1764.sh $K/hiss1764.py \
    $K/detail1764.py $K/reads-lane1764.sh $S/ \
    && cp $F/c1-s42-first.png $S/frames/ow-first.png && cp $F/c1-s42-last.png $S/frames/ow-last.png || exit 3
  chmod 755 $S/*.sh
  nice -n 19 rsync -a -c --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh $SO" $S/ $BOX:$L/ \
    || { echo "send1764: staging failed"; exit 3; }
  rsh "cd $L && grep -c '# READY1205' drive1712.py && sha256sum frames/ow-first.png cases1764.json job1764.sh | cut -c1-90 \
    && ls $T/t1757/tasks/ && cat $T/t1757/tree-3dba04a274bc/COMMIT" || { echo "send1764: the staged kit does not read back"; exit 3; }
  if rsh test -e $FOLD/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; then echo "FOLD-WHOLE: the v1.2 fold is there, no cold job sent"; exit 0; fi
  free=$(rsh "df -BG --output=avail $T | tail -1 | tr -dc 0-9")
  echo "send1764: free on the lane ${free:-?} G"
  if [ "${free:-0}" -lt 80 ]; then  # room: old lossless frames of finished FastH3 tasks go (room1764.sh), then read again
    rsh "$L/room1764.sh"
    free=$(rsh "df -BG --output=avail $T | tail -1 | tr -dc 0-9")
    echo "send1764: free on the lane after room1764.sh ${free:-?} G"
  fi
  [ "${free:-0}" -ge 80 ] || { echo "ROOM: under 80 G free on the lane (${free:-?} G): the cold job is not started"; exit 3; }
  rsh "$L/job1764.sh flash t1764-cold 570 t1764v12cold-served $P1 $EB lightx2v"
elif [ $N = ab ]; then
  free=$(rsh "df -BG --output=avail $T | tail -1 | tr -dc 0-9")
  echo "send1764: free on the lane ${free:-?} G"
  [ "${free:-0}" -ge 12 ] || { echo "ROOM: under 12 G free on the lane (${free:-?} G): the arms are not started"; exit 3; }
  rsh "$L/both1764.sh t1764-ab $P2 $E 570 v13,v12"
elif [ $N = ab2 ]; then  # what ab left open (it failed at the change of length): one process a length, seq1764.sh
  nice -n 19 rsync -a -c --timeout=120 -e "ssh $SO" tt-project/t1764/seq1764.sh $BOX:$L/ && rsh "test -x $L/seq1764.sh" \
    || { echo "send1764: staging failed"; exit 3; }
  free=$(rsh "df -BG --output=avail $T | tail -1 | tr -dc 0-9")
  echo "send1764: free on the lane ${free:-?} G"
  [ "${free:-0}" -ge 12 ] || { echo "ROOM: under 12 G free on the lane (${free:-?} G): the arms are not started"; exit 3; }
  PA=wlows-n243-f4-a-s42,lows-n243-f4-a-s42,lows-n243-f4-a-s43; PB=wlows-n124-f4-a-s42,lows-n124-f4-a-s42,lows-n124-f4-a-s43
  rsh "$L/seq1764.sh t1764-ab2 $E 570 v12:$PA v13:$PB v12:$PB"
else
  echo "send1764: cold, ab or ab2"; exit 2
fi
