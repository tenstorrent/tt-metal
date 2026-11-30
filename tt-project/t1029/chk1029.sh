#!/bin/bash
# t1029: block 1 of the reference's forward $1 from the device's own input on blx04, 4 threads through fasth3-cpu,
# every 16th token of its output kept in $D/xb/chk$1/sub1.pt. xb1029.sh compares the same block from an exabox node
# with it (xbcmp1029.py) before anything from exabox is used. About 91 G of memory for a few minutes.
i=${1:-3}
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; O=$D/xb/chk$i
[ -s $O/sub1.pt ] && { echo "$O/sub1.pt is there"; exit 0; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp REF_SUB=1:$O/sub1.part REF_STOP_AFTER=1
mkdir -p $O; cd $P/t1029 || exit 10
$P/harness/bin/fasth3-cpu python -u ref1029.py run --pr $D/src/diffusers-pr14355 --tree $D/tree-4dd5215c522c \
  --ckpt /home/sulphur/models/v1/v1t.safetensors --embeds $D/tf$i/emb_dev.pt --seed 6 --frames 107 --from-step $i \
  --state $D/tf$i/in$i.pt --only-step --out $O --threads 4 --pool 4
rc=$?; [ -s $O/sub1.part ] && mv $O/sub1.part $O/sub1.pt
echo "rc $rc; $(ls -la $O | tr '\n' ' ')"; [ -s $O/sub1.pt ]
