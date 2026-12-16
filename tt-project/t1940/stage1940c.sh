#!/bin/bash
# Task 1940, blx04 side: stages this task's job folder on yyz2-c21u08 (/mnt/raid/smarton/fasth3-c21u08/t1940) for the
# broker kit (templates/broker-box), after task 1936's stage1936c.sh: bin/job1940c.sh, in/ (drive1940.py = task 1936's
# driver with the clip length from T1940_FRAMES and the latent recorder behind T1940_SAVE=1, post1936.py, the export
# modules, prompt.txt, home.png), env/ (the served keys, seed 42, saves on; one for 243 and one for 121 frames) and
# job.env. The kernel cache starts as a copy of task 1936's warm one. CPU-only: run under `ttp lock --cpu yyz2-c21u08`.
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1940
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
D=$P/t1936/box; DRV=$P/t1940/box/drive1940.py; IN=/home/smarton/fasth3/data/t1912/in
mkdir -p /home/smarton/fasth3/data/t1940/tmp
S=$(mktemp -d /home/smarton/fasth3/data/t1940/tmp/stage-c21.XXXXXX); trap 'rm -rf "$S"' EXIT
mkdir -p $S/bin $S/in $S/env
/home/smarton/fasth3/tt-metal/python_env/bin/python -I -B $P/t1940/gen1940.py $D/drive_flash1936.py $DRV > /dev/null
for f in $DRV $D/post1936.py $P/t1936/export1936.py $P/t1927/box/export1927.py $P/t1923/box/export1923.py; do
  /home/smarton/fasth3/tt-metal/python_env/bin/python -I -B -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" $f
done
grep -q '# READY1205' $DRV && grep -q '_stop_gate' $DRV && grep -q 'T1205_STOP_FILE' $DRV && grep -q '_rec_install(pipeline)' $DRV
bash -n $P/t1940/job1940c.sh
cp $P/t1940/job1940c.sh $S/bin/
cp $DRV $D/post1936.py $P/t1936/export1936.py $P/t1927/box/export1927.py $P/t1923/box/export1923.py $IN/prompt.txt $IN/home.png $S/in/
conv() { grep -vE '^(T1599_DRIVER|T1936_IN|T1588_BUILD|T1936_SEEDS)=' $1 | sed -e 's|^H3_TRANSFORMER_FILE=.*|H3_TRANSFORMER_FILE=/mnt/raid/smarton/fasth3-t1936/v1t.safetensors|' \
  -e "s|^MINIMAX_H3_LOWRES_UPSCALER=.*|MINIMAX_H3_LOWRES_UPSCALER=$T/models/upscaler/upscaler.safetensors|"; }
{ conv $D/t1936.env; echo T1936_SEEDS=42; echo T1940_SAVE=1; } > $S/env/s42.env
{ conv $D/t1936.env; echo T1936_SEEDS=42; echo T1940_SAVE=1; echo T1940_FRAMES=121; } > $S/env/s42f121.env
{ conv $D/t1936.env; echo T1936_SEEDS=42; } > $S/env/s42plain.env
! grep -n '/mnt/sulphur' $S/env/*.env
diff <(grep -vE 'TRANSFORMER_FILE|LOWRES_UPSCALER|T1599_DRIVER|T1936_IN|T1936_SEEDS' $D/t1936.env | sort) <(grep -vE 'TRANSFORMER_FILE|LOWRES_UPSCALER|T1936_SEEDS|T1940_' $S/env/s42.env | sort) && echo "s42.env: the served keys, only the two paths, the seed list and the save switch differ"
echo "TT_METAL_HOME=$T/build-f1d42f712847" > $S/job.env
tar -C $S -czf - bin in env job.env | $SSH $BOX "set -e; mkdir -p $Q/cwd $Q/rc $Q/out $Q/home $Q/tmp $Q/cache $Q/jobs; tar -C $Q -xzf -; chmod +x $Q/bin/job1940c.sh
  [ -d $Q/cache/jit-f1d42f712847 ] || { cp -a $T/t1936/cache/jit-f1d42f712847 $Q/cache/jit-f1d42f712847.part && mv $Q/cache/jit-f1d42f712847.part $Q/cache/jit-f1d42f712847; }
  cd $Q; sha256sum bin/job1940c.sh in/* env/* job.env | cut -c1-16,65-; timeout 30 du -sxh $Q/cache | cut -f1; df -h --output=avail /mnt/raid | tail -n 1; tail -n 2 /mnt/raid/smarton/fasth3-t1936/get.log | cut -c1-160" > $S/remote.txt
(cd $S && sha256sum bin/job1940c.sh in/* env/* job.env | cut -c1-16,65-) > $S/local.txt
diff <(head -n $(wc -l < $S/local.txt) $S/remote.txt) $S/local.txt && echo "STAGED $(wc -l < $S/local.txt) files equal on $BOX"; tail -n +$(($(wc -l < $S/local.txt) + 1)) $S/remote.txt
