#!/bin/bash
# stage1876.sh PART: task 1876 staging on yyz2-d30u08 (our folder /mnt/raid/smarton/fasth3-t1876; file copies only, no lock).
#   in      start noise of task 1825 (three files), record.json, the start picture, the prompt  -> in/
#   ref     the authors' forward00.pt (their x, v of forward 1, for the job's own v-against line) -> in/ref/
#   text    the authors' text encoder state text-state.pt (30 MB)                                -> in/ref/
#   kit     drive1876.py, devjob1876.sh                                                           -> bin1876/
set -uo pipefail
PART=${1:?in, ref, text or kit}
B=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-t1876; K=/home/smarton/fasth3/tt-metal/tt-project/t1876
R=/home/smarton/fasth3/data/fold-check/read/out-rest
CP() { timeout 280 ttp copy -- rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@"; }
case $PART in
  in) CP $R/noise-condition.pt $R/noise-video.pt $R/noise-audio.pt $R/record.json $K/in1876/prompt.txt \
        /home/smarton/fasth3/data/t1431/frames/ex4-first.png $B:$Q/in/ ;;
  ref) CP $R/forward00.pt $B:$Q/in/ref/ ;;
  text) CP $R/text-state.pt $B:$Q/in/ref/ ;;
  kit) CP $K/drive1876.py $K/devjob1876.sh $B:$Q/bin1876/ ;;
  *) echo "stage1876.sh in|ref|text|kit"; exit 2 ;;
esac
rc=$?; echo "[stage1876 $PART $(date +%H:%M:%S)] rc $rc"; exit $rc
