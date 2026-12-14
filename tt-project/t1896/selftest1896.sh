#!/bin/bash
# tt-project/t1896/selftest1896.sh [scratch dir]: the no-device self test of task 1896's driver and row reader on the
# project host (run it as `tt-project/harness/bin/fasth3-cpu bash tt-project/t1896/selftest1896.sh`). Stand-ins for
# the pipeline and the forward, the devices hidden, a ledger of its own: o1 D,sham,R,Z (ledger 4), o2 R0,Z0 (ledger
# 6), o3 a 7th forward (must be refused), then rows1896.py on o1 and on o1 + o2. Prints one line per step and
# `SELFTEST1896 PASS` or `SELFTEST1896 FAIL <what>`; code 0 or 1.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
B=/home/smarton/fasth3/data/builds/7521c0d87053
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
P=/home/smarton/fasth3/data/t1896
S=${1:-$P/selftest2}
IN=$P/selftest/in
rm -rf "$S"
mkdir -p "$S/rows" "$S/home" "$S/tmp" || exit 1
cp "$P/prep/R.npy" "$P/prep/D.npy" "$P/prep/D32.npy" "$P/RULE" "$P/RULE.v1" "$S/rows/" || exit 1
fail=
run() { # run <tag> <arms>
  mkdir -p "$S/$1"
  env -i PATH=/usr/bin:/bin HOME="$S/home" TMPDIR="$S/tmp" LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" \
    TT_METAL_HOME="$B" PYTHONPATH="$B:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    TT_VISIBLE_DEVICES= MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    MINIMAX_H3_AUDIO_T_SHARD=0 T1809_FLASH="$S/none" T1809_CELL=voice T1809_MODE=ref T1809_FORWARDS=6 \
    T1809_ROOT="$S/$1" T1809_IN="$IN" T1809_ARM="$1" T1809_OVR= T1809_DEADLINE=$(($(date +%s) + 300)) \
    T1809_SHA=selftest T1809_JOB="$1" T1809_CMP= T1870_BASE="$PWD/tt-project/t1842/drive1842.py" \
    T1896_OUT="$S/$1/dump" T1896_ARMS="$2" T1896_ROWS="$S/rows" T1896_LEDGER="$S/forwards.log" \
    T1896_TREE=selftest T1896_SELFTEST=1 timeout -k 10 200 "$PY" -u tt-project/t1896/drive1896.py > "$S/$1/run.log" 2>&1
  echo "$1 ($2): rc $?, ledger $(grep -c '[^[:space:]]' "$S/forwards.log" 2> /dev/null); $(grep -m1 '^SELFTEST' "$S/$1/run.log" | cut -c1-900)"
}
run o1 D,sham,R,Z
grep -q '^SELFTEST {"complete": true' "$S/o1/run.log" || fail="$fail o1"
run o2 R0,Z0
grep -q '^SELFTEST {"complete": true' "$S/o2/run.log" || fail="$fail o2"
run o3 R0
grep -q 'refused' "$S/o3/run.log" && [ "$(grep -c '[^[:space:]]' "$S/forwards.log")" = 6 ] || fail="$fail o3-not-refused"
for dirs in "$S/o1/dump" "$S/o1/dump $S/o2/dump"; do
  # shellcheck disable=SC2086 # one or two folders
  "$PY" -I -B tt-project/t1896/rows1896.py $dirs > "$S/rows.out" 2>&1
  rc=$?
  echo "rows1896.py $(wc -w <<< "$dirs") dump(s): rc $rc; $(tail -n 3 "$S/rows.out" | cut -c1-300 | tr '\n' ' ')"
  [ $rc = 0 ] || fail="$fail rows"
done
[ -z "$fail" ] && { echo "SELFTEST1896 PASS ($S)"; exit 0; }
echo "SELFTEST1896 FAIL$fail ($S)"
exit 1
