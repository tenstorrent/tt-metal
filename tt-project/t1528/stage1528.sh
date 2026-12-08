#!/bin/bash
# FastH3 task 1528: CPU-and-disk staging of the picture lane on yyz2-d26u02, from blx04 (project root).
#   stage1528.sh look         read only: markers, lane scripts, job inputs, caches, holders of the chips' device files
#   stage1528.sh port         send the port overlay, the staging tool, the Flash driver and the Flash task script
#                             (tar over ssh from task 1467's local stage), then build tree-ddc859a8060c on the box
#   stage1528.sh collect      CPU only, no device: pytest --collect-only of the Flash driver in the job's environment
#   stage1528.sh wrapper F    put the wrapper F (a file under tt-project/t1528/) on the box as bin/job1528.sh, bash -n it
# Nothing here opens a chip or calls the broker. On the box: nice 19 on CPUs 60-63 (away from the push checks'
# 4,5,36-41, the CPU renders' 4-31 and weka's 1,2). No ssh in minutes ending in 7, 8, 9 (tt-buddy's reach check).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
A=yyz2-d26u02; T=/mnt/raid/smarton/fasth3-dev1452; S=/home/smarton/fasth3/data/t1467/stage; P=tt-project/harness/bin
case $(date +%M) in ?7|?8|?9) echo "stage1528: minute of tt-buddy's reach check, not now"; exit 75 ;; esac
rsh() { timeout 170 $P/ttp lock --shared $A -- $P/ssh -o BatchMode=yes -o ConnectTimeout=30 $A "$1"; }
LOOK="cd $T || exit 3; hostname -s; ls -d DONE-* tree-* 2> /dev/null | tr '\n' ' '; echo; ls -l bin tasks/* 2> /dev/null | cut -c1-110; \
ls in | tr '\n' ' '; echo; ls in/frames 2> /dev/null | tr '\n' ' '; echo; du -sh cache/jit cache/dit 2> /dev/null; tail -n 4 port.log 2> /dev/null | cut -c1-200; \
cat tree-ddc859a8060c/COMMIT 2> /dev/null; df -h /mnt/raid | tail -n 1; uptime"
case ${1:?look, port, collect or wrapper} in
look) rsh "$LOOK" < /dev/null ;;
port)
  for f in in/port-ddc859a8060c.tar bin/flash1467.sh bin/drive_flash1467.py bin/setup1467.sh tasks/t1467/flash.sh; do [ -s $S/$f ] || { echo "missing $S/$f"; exit 3; }; done
  cmp -s tt-project/t1467/flash1467.sh $S/bin/flash1467.sh && cmp -s tt-project/t1467/drive_flash1467.py $S/bin/drive_flash1467.py \
    && cmp -s tt-project/t1467/flashtask1467.sh $S/tasks/t1467/flash.sh || { echo "the local stage differs from the tracked scripts"; exit 3; }
  tar -C $S -cf - in/port-ddc859a8060c.tar bin/flash1467.sh bin/drive_flash1467.py bin/setup1467.sh tasks/t1467/flash.sh | \
    rsh "cd $T || exit 3; [ \$(hostname -s) = bh-glx-803-d26u02 ] || exit 3; nice -n 19 taskset -c 60-63 tar -xf - || exit 5; chmod 755 bin/flash1467.sh tasks/t1467/flash.sh; \
CPUS1467=60-63 nice -n 19 taskset -c 60-63 bash bin/flash1467.sh port < /dev/null; echo \"port rc \$?\"; $LOOK" ;;
collect)
  rsh "bash -s" <<'REMOTE'
T=/mnt/raid/smarton/fasth3-dev1452; B=$T/tt-metal-74d30a3909cd; W=$T/tree-ddc859a8060c; O=$T/out
[ $(hostname -s) = bh-glx-803-d26u02 ] && [ -e $T/DONE-port-ddc859a8060c ] || exit 3
mkdir -p $O/home $T/tmp/job || exit 3
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_pre1528.py
cp $T/bin/drive_flash1467.py $DRV || exit 3
cd $O || exit 3
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$T/models/flash \
  T1205_ROOT=$O/flash/pre1528 T1205_LABEL=pre1528 T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44 T1205_OPT= T1205_SHA=$(cat $W/COMMIT) \
  T1205_DEADLINE=$(($(date +%s) + 300)) T1205_JOB=pre1528 T1467_BUILD=1 \
  timeout -k 10 150 nice -n 19 taskset -c 60-63 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -q \
  -p no:cacheprovider --collect-only "$DRV" -k test_t1205 2>&1 | tail -n 12 | cut -c1-220
echo "collect rc ${PIPESTATUS[0]}"
rm -f $DRV
REMOTE
  ;;
wrapper)
  F=tt-project/t1528/${2:?file}; [ -s $F ] && bash -n $F || { echo "no such wrapper, or it does not parse"; exit 3; }
  rsh "cd $T || exit 3; [ \$(hostname -s) = bh-glx-803-d26u02 ] || exit 3; cat > bin/job1528.sh.new && bash -n bin/job1528.sh.new && chmod 755 bin/job1528.sh.new && mv bin/job1528.sh.new bin/job1528.sh && sha256sum bin/job1528.sh | cut -c1-16" < $F ;;
*) echo "look, port, collect or wrapper"; exit 2 ;;
esac
