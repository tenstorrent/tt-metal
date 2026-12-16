#!/bin/bash
# Task 1966, job C (line length) reads on yyz2-c31u02 (CPU only, nice 19, under ttp lock --cpu): words, pause-based segments and cut recipe
# per folder (task 1973's readfolder1973.sh), then whose1959 (voice B kept). Tracks staged in data/t1966/trk/{c1,c2}.
set -eu
D=/home/smarton/fasth3/data/t1966; K=/home/smarton/fasth3/tt-metal/tt-project; H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1966c
O=$D/rows/c; mkdir -p $O
bash $K/t1973/readfolder1973.sh $D/trk/c1 t1966c1 $O/c1 $K/t1966/prompts/short.txt 4 base
LINE1973="The quick delivery arrives on Tuesday morning before the market opens, so please check the front door and sign for it when the driver knocks." bash $K/t1973/readfolder1973.sh $D/trk/c2 t1966c2 $O/c2 $K/t1966/prompts/line25.txt 4 base
L=$O/list-whose.tsv; : > $L
for c in c1 c2; do for f in $D/trk/$c/*.npy; do b=$(basename $f); t=${b%.npy}; pr=${t%%-*}; s=${t##*-s}
  printf '%s\t%s\t-\t-\tvoice\t%s\t4\t%s\t%s\n' "hybrid-$c-$t" "t1966c/wav/$c/$b" "$s" "$pr" "hybrid $c" >> $L; done; done
ssh -o BatchMode=yes $H "rm -rf $R; mkdir -p $R/wav $R/out"
rsync -a -e "ssh -o BatchMode=yes" $D/trk/c1 $D/trk/c2 $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $L $D/../t1942/in/voiceB-ref.wav $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/whose1959.py $B $R/list-whose.tsv $R/out > $R/whose.log 2>&1; echo whose rc=\$?"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $O/
echo stage-c-done
