#!/bin/bash
# Task 1936, blx04 side: stages this task's job folder on yyz2-c21u08 (/mnt/raid/smarton/fasth3-c21u08/t1936) for the
# broker kit (templates/broker-box): bin/job1936c.sh, in/ (the driver, post1936.py, the three export modules, prompt.txt,
# home.png), env/ (c21.env, c21b.env with the leaf build on, c21so.env with the speed defaults off), job.env, cwd/.
# Disk only, under 1 MB, nothing outside that folder and this task's KEEP.txt; no device, nothing submitted.
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1936
SSH="timeout 240 ssh -o BatchMode=yes -o ConnectTimeout=12"
D=$P/t1936/box; DRV=$D/drive_flash1936.py; IN=/home/smarton/fasth3/data/t1912/in
S=$(mktemp -d /home/smarton/fasth3/data/t1936/tmp/stage-c21.XXXXXX); trap 'rm -rf "$S"' EXIT
mkdir -p $S/bin $S/in $S/env
grep -q '# READY1205' $DRV; grep -q '_stop_gate' $DRV; grep -q T1205_STOP_FILE $DRV
for f in $DRV $D/post1936.py $P/t1936/export1936.py $P/t1927/box/export1927.py $P/t1923/box/export1923.py; do
  python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' $f
done
bash -n $P/t1936/job1936c.sh
cp $P/t1936/job1936c.sh $S/bin/
cp $DRV $D/post1936.py $P/t1936/export1936.py $P/t1927/box/export1927.py $P/t1923/box/export1923.py $IN/prompt.txt $IN/home.png $S/in/
conv() { grep -vE '^(T1599_DRIVER|T1936_IN|T1588_BUILD)=' $1 | sed -e 's|^H3_TRANSFORMER_FILE=.*|H3_TRANSFORMER_FILE=/mnt/raid/smarton/fasth3-t1936/v1t.safetensors|' \
  -e "s|^MINIMAX_H3_LOWRES_UPSCALER=.*|MINIMAX_H3_LOWRES_UPSCALER=$T/models/upscaler/upscaler.safetensors|"; }
conv $D/t1936.env > $S/env/c21.env
{ conv $D/t1936.env; echo T1588_BUILD=1; } > $S/env/c21b.env
conv $D/t1936so.env > $S/env/c21so.env
grep -c '^H3_TRANSFORMER_FILE=/mnt/raid/smarton/fasth3-t1936/v1t.safetensors$' $S/env/c21.env $S/env/c21b.env $S/env/c21so.env | tr '\n' ' '; echo
! grep -n '/mnt/sulphur' $S/env/*.env
diff <(grep -vE 'TRANSFORMER_FILE|LOWRES_UPSCALER|T1599_DRIVER|T1936_IN' $D/t1936.env | sort) <(grep -vE 'TRANSFORMER_FILE|LOWRES_UPSCALER' $S/env/c21.env | sort) && echo "c21.env: the served keys, only the two paths differ"
echo "TT_METAL_HOME=$T/build-f1d42f712847" > $S/job.env
tar -C $S -czf - bin in env job.env | $SSH $BOX "set -e; mkdir -p $Q/cwd $Q/rc $Q/out $Q/home $Q/tmp $Q/cache $Q/jobs; tar -C $Q -xzf -; chmod +x $Q/bin/job1936c.sh
  K=/mnt/raid/smarton/fasth3-t1936/KEEP.txt
  for p in $Q $T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln $T/cache/dit/minimax-h3/.comfy_pruned_v1t_40222982712_resident_adaln.t1588-staging; do grep -qxF \"\$p\" \$K || echo \"\$p\" >> \$K; done
  cd $Q; sha256sum bin/job1936c.sh in/* env/* job.env | cut -c1-16,65-; wc -l < \$K; cat /mnt/raid/smarton/fasth3-t1936/SHA256SUMS | cut -c1-90
  sha256sum $T/models/upscaler/upscaler.safetensors | cut -c1-80; ls -l $T/models/upscaler/upscaler.safetensors | cut -d' ' -f5; df -h --output=avail /mnt/raid | tail -n 1"
(cd $S && sha256sum bin/job1936c.sh in/* env/* job.env | cut -c1-16,65-)
echo STAGED
