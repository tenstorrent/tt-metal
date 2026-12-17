#!/bin/bash
# t2019: stage the driver, the box job body, the two start pictures and prompts on yyz2-c21u08's FastH3 lane (small files only, no weights, no device).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2019; BOX=yyz2-c21u08; IN=/home/smarton/fasth3/data/t2019/in
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
mkdir -p $IN
cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png $IN/ex4.png && cp /home/smarton/fasth3/data/t1912/in/home.png $IN/home.png && cp /home/smarton/fasth3/data/t1912/in/prompt.txt $IN/home.txt || exit 7
python3 -c "import json; open('$IN/ex4.txt', 'w').write(json.load(open('/home/smarton/fasth3/data/t1586/cases.json'))['ex4']['video_prompt'])" || exit 7
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2019: job.env"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $D/drive2019.py $D/fasth3_ab.py $D/run2019-box.sh $BOX:$Q/job/ || exit 7
scp -q -o BatchMode=yes -o ConnectTimeout=30 $IN/ex4.png $IN/ex4.txt $IN/home.png $IN/home.txt $BOX:$Q/in/ || exit 7
( cd $D && sha256sum drive2019.py fasth3_ab.py run2019-box.sh | cut -c1-16,65-; cd $IN && sha256sum ex4.png ex4.txt home.png home.txt | cut -c1-16,65- ) > /tmp/t2019-local.sha
$SSH $BOX "cd $Q && (cd job && sha256sum drive2019.py fasth3_ab.py run2019-box.sh | cut -c1-16,65-; cd ../in && sha256sum ex4.png ex4.txt home.png home.txt | cut -c1-16,65-) > /tmp/t2019-box.sha; cat /tmp/t2019-box.sha; rm -f /tmp/t2019-box.sha; wc -c in/ex4.txt in/home.txt | head -2; cut -c1-120 job.env; bash -n job/run2019-box.sh && echo syntax ok; df -BM --output=avail /mnt/raid | tail -1" > /tmp/t2019-box.out || exit 7
head -7 /tmp/t2019-box.out | diff -q - /tmp/t2019-local.sha && echo "sha match"; tail -n +8 /tmp/t2019-box.out
echo "stage2019 done"
