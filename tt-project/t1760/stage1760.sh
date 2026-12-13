#!/bin/bash
# stage1760.sh [file ...]: stages task 1760's files in task 1756's lane folder on yyz2-d30u08 (files only, no device):
# the pier picture's inputs (the voices are copied on the box from in-man), the job and read scripts, the procs
# lists (procs/*.txt here) and any further file named (a driver copy). sha256 of each checked. Safe to run again.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
V=/home/smarton/fasth3/private/voice-ref; S="ssh -o BatchMode=yes -o ConnectTimeout=12"; H=$P/t1760
X=$(mktemp -d /tmp/t1760-stage.XXXXXX); trap 'rm -rf $X' EXIT
timeout 60 $S $BOX "set -e; mkdir -p $Q/in-pier $Q/procs $Q/read; cp -p $Q/in-man/voiceA-ref.wav $Q/in-man/voiceB-ref.wav $Q/in-man/voiceA-2nd.wav $Q/in-pier/" || { echo "stage: folders failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $V/set-pier/first.jpg $V/set-pier/last.jpg $V/set-pier/prompt.txt $BOX:$Q/in-pier/ || { echo "stage: pier inputs failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $H/job1760.sh $H/read1760.py "$@" $BOX:$Q/ || { echo "stage: scripts failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $H/procs/ $BOX:$Q/procs/ || { echo "stage: procs failed"; exit 4; }
( cd $V/set-pier && sha256sum first.jpg last.jpg prompt.txt | sed 's|  |  in-pier/|'; cd $V/set && sha256sum voiceA-ref.wav voiceB-ref.wav voiceA-2nd.wav | sed 's|  |  in-pier/|'
  cd $H && sha256sum job1760.sh read1760.py; for f in "$@"; do ( cd $(dirname $f) && sha256sum $(basename $f) ); done; cd $H && sha256sum procs/*.txt ) > $X/want
timeout 60 $S $BOX "cd $Q && sha256sum $(cut -c67- $X/want | tr '\n' ' ')" > $X/got 2>&1
diff $X/got $X/want > /dev/null || { echo "stage: files differ"; diff $X/got $X/want | head -n 4 | cut -c1-200; exit 5; }
echo "stage: $(grep -c . $X/want) files match"
