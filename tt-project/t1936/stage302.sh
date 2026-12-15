#!/bin/bash
# t1936, blx04 side: puts this task's small files into FastH3's lane on om-f3-gbh02 (/mnt/sulphur/fasth3): the driver
# in/drive_flash1936.py, its inputs in/t1936/ (post1936.py, the three export modules, prompt.txt, home.png) and the key
# files tasks/t1936.env, t1936b.env, t1936so.env. Disk only, under 1 MB, nothing outside the lane folder, no device,
# nothing submitted, the lane's job script untouched.
# Usage: ttp lock om-f3-gbh02 -- tt-project/t1936/stage302.sh
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=om-f3-gbh02; T=$(head -n 1 $P/t1599/LANE)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; SCP="scp -q -o BatchMode=yes -o ConnectTimeout=20"
case $T in /mnt/sulphur/fasth3) ;; *) echo "stage302: lane folder $T"; exit 2 ;; esac
D=$P/t1936/box; DRV=$D/drive_flash1936.py; IN=/home/smarton/fasth3/data/t1912/in
SMALL="$D/post1936.py $P/t1936/export1936.py $P/t1927/box/export1927.py $P/t1923/box/export1923.py $IN/prompt.txt $IN/home.png"
grep -q '# READY1205' $DRV; grep -q '_stop_gate' $DRV; grep -q T1205_STOP_FILE $DRV
for f in $DRV $D/post1936.py $P/t1936/export1936.py $P/t1927/box/export1927.py $P/t1923/box/export1923.py; do
  python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' $f
done
grep -q '^T1599_DRIVER=drive_flash1936.py$' $D/t1936.env; grep -q '^T1588_BUILD=1$' $D/t1936b.env; ! grep -q T1588_BUILD $D/t1936.env $D/t1936so.env
$SSH $BOX "set -e; mkdir -p $T/in/t1936.new; test -r /mnt/sulphur/models/v1/v1t.safetensors; test -r /mnt/sulphur/models/v1/upscaler.safetensors"
$SCP $SMALL $BOX:$T/in/t1936.new/
$SCP $DRV $BOX:$T/in/drive_flash1936.py.new
$SCP $D/t1936.env $D/t1936b.env $D/t1936so.env $BOX:$T/in/t1936.new/
$SSH $BOX "set -e; cd $T; mkdir -p in/t1936; for f in t1936.env t1936b.env t1936so.env; do mv in/t1936.new/\$f tasks/\$f; done
  mv in/t1936.new/* in/t1936/; rmdir in/t1936.new; mv in/drive_flash1936.py.new in/drive_flash1936.py
  sha256sum in/drive_flash1936.py in/t1936/* tasks/t1936*.env | cut -c1-16,65-; df -h --output=avail $T | tail -n 1"
sha256sum $DRV $SMALL $D/t1936*.env | cut -c1-16,65- | sed 's|/home/smarton/fasth3/||'
echo STAGED
