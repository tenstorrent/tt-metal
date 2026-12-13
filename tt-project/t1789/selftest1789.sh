#!/bin/bash
# t1789: the CPU check of the noise hook, on the box's CPUs (run under `ttp lock --cpu yyz2-d30u08`). No device.
set -u
C=/home/smarton/fasth3/tt-metal/tt-project/t1789; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1789; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
$SSH $BOX "mkdir -p $Q/cwd $Q/tmp-self $T/home" && rsync -a --timeout=60 -e "$SSH" $C/drive1789.py $C/selftest1789.py $BOX:$Q/ || exit 3
for ARM in fl st; do
  $SSH $BOX "cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=4 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    T1789_ROOT=$Q/tmp-self T1789_IN=$Q/in T1789_MODEL=lx T1789_ARM=$ARM T1789_MODE=ref T1789_ADAPTERS=$T/models/lightx2v-h3-turbo \
    nice -n 19 timeout 240 $T/venv/bin/python -u $Q/selftest1789.py 2>&1 | grep -E 'SELFTEST|Error|assert|Traceback' | tail -n 6 | cut -c1-600"
done
$SSH $BOX "ls $T/models/lightx2v-h3-turbo | grep -c -E 'ref2v_turbo_4step_v1.0_768p_bf16|fl2v_turbo_4step_v1.3_768p_bf16|hyperflow_8step_v1.0'; rmdir $Q/tmp-self 2> /dev/null; ls $T | tr '\n' ' ' | cut -c1-300; df -h $T | tail -n 1"
