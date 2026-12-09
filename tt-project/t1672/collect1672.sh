#!/bin/bash
# collect1672.sh (lane, CPU only, nice 19): each driver imports and collects against its own tree and
# build, before any device job. It lives in <lane>/t1672/in/. Opens no device.
set -u
X=$(cd "$(dirname "$0")/.." && pwd)
T=$(cd "$X/.." && pwd)
PLAN=wex4s-n243-f6-t-s44,ex4s-n243-f6-t-s44
mkdir -p $T/home $T/tmp/job $X/probe || exit 3
chk() { # <o|h> <tree> <build> <driver> <kernel cache>
  local a=$1 W=$2 B=$3 r
  local DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_collect1672_$a.py
  mkdir -p $X/probe/collect-$a
  cp $X/in/$4 $DRV || return 3
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib \
    TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W \
    PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$5 \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$T/models/flash \
    T1205_ROOT=$X/probe/collect-$a T1205_LABEL=collect$a T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
    T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=0 \
    T1205_JOB=collect T1205_STOP_FILE=$X/probe/collect-$a/stop-request T1205_FIRST=flash \
    T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors \
    nice -n 19 $T/venv/bin/python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" \
    -k test_t1205 > $X/probe/collect-$a/collect.log 2>&1
  r=$?
  rm -f $DRV
  tail -n 8 $X/probe/collect-$a/collect.log | cut -c1-300
  echo "collect $a rc $r"
  return $r
}
bad=0
chk o $T/tree-f45ee407c95d $T/build-a29b7b89691c drive_ours1672.py $T/cache/jit || bad=1
chk h $X/tree-4bf18ea1f153 $X/main-87a83b29395d drive_his1672.py $X/jit || bad=1
[ $bad = 0 ] && echo "COLLECT OK" || echo "COLLECT FAILED"
exit $bad
