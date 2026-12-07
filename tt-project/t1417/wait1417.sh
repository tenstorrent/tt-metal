#!/bin/bash
# task 1417 wait probe (read-only, run from the project root, under a minute). Exit 0 when the project's machine list names
# yyz2-c28u02 and no render of ours was started there yet (beanfield.started), when the blx04 render ended another forward
# (pieces.seen holds the count already reported), or when a listed exabox node of exabox/nodes-allowed left drain; else one
# constant line and exit 1.
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/t1417; P=/home/smarton/fasth3/data/t1417/ref/ex4-s44-f107-card-olderos/pieces.log
if [ ! -e $H/beanfield.started ] && timeout 20 $R/tt-project/harness/bin/ttp config FastH3 machines.allowed 2> /dev/null | grep -q yyz2-c28u02; then
  echo "t1417: machines.allowed names yyz2-c28u02 and no render of ours was started there yet"; exit 0
fi
n=$(grep -c 'piece [0-9]* rc' $P 2> /dev/null); seen=$(cat $H/pieces.seen 2> /dev/null || echo 0)
[ "${n:-0}" -gt "$seen" ] && { echo "t1417: the blx04 render ended forward $n (reported: $seen)"; exit 0; }
st=$(timeout 30 $R/tt-project/harness/bin/fasth3-exabox-conn ssh "sinfo -h -N -n bh-glx-120-b05u02,bh-glx-120-b03u08,bh-glx-120-a06u08,bh-glx-120-a09u08,bh-glx-120-a09u02 -o '%N %T'" 2> /dev/null < /dev/null | sort -u | grep -E ' (idle|mixed|allocated)' | tr '\n' ' ')
[ -n "$st" ] && { echo "t1417: a listed exabox node left drain: $st"; exit 0; }
echo "t1417: waiting for the next forward of the blx04 render, a listed exabox node out of drain, or yyz2-c28u02 on the machine list"; exit 1
