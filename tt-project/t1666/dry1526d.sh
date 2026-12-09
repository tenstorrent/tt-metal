#!/bin/bash
# t1666, blx04 side, CPU only: a dry run of t1526/arm1526d.sh's stop loop with stand-ins, no device and no lane host.
# After t1649/dry1649.sh, whose stand-in "python" it takes (the driver's part: it opens nothing). arm1526d.sh is no
# job<n>.sh body: it runs inside a job of job1467.sh with T1467_T, T1467_JOB, T1467_JOBDIR and T1467_DEADLINE, has
# no stop call of its own and takes its stop as a signal to the body or 25 s past its deadline. The body runs as it
# is (0 lines changed): a throw-away lane folder /home/smarton/fasth3/data/t1666/dry-1526d holds what it checks for.
# Cases: A SIGTERM to the body, a driver that takes the stop file -> exit 7, no signal to the driver; B a driver that
# does not take the stop file -> SIGTERM after 4 s, exit 7; C the driver ends by itself -> DONE, exit 0; D a driver
# that ignores SIGTERM -> no SIGTERM (not caught), SIGUSR1 at 8 s, never SIGKILL, the body waits (DONE); E the
# caller's pipe is gone and a stop -> exit 7; G a stop before the driver's gate -> 1 skipped counts as stopped,
# exit 7; F 25 s past the deadline (110 s) -> the stop file, exit 7. Every case ends with the driver's own exit.
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1666/dry1526d.sh [cases, default "A B C D E G F"]
set -uo pipefail
CASES=${1:-A B C D E G F}
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1666/dry-1526d; BODY=${DRY_BODY:-$P/t1526/arm1526d.sh}
SHA=4c8f8bd1563f43a701639882bf735feb6bad7819; W=$D/tree-4c8f8bd1563f; B=$D/tt-metal-74d30a3909cd; K=$D/tasks/t1526
E=$D/cache/dit/minimax-h3; F=$D/models/flash/fl2va_bf16; ROOT=$D/out/t1526/flashoff-mo
rm -rf $D
echo "DRY: 1526d body $BODY sha256 $(sha256sum < $BODY | cut -c1-12)"
miss=0
if grep -nE 'kill +-(9|KILL|s +KILL)|timeout +-|p[k]ill|kill[a]ll' $BODY; then miss=1; echo "DRY: miss 1526d static: a SIGKILL or timeout line";
elif [ "$(grep -cE 'kill -(TERM|USR1) \$PID' $BODY)" != 2 ]; then miss=1; echo "DRY: miss 1526d static: signal lines to the driver";
else echo "DRY: ok 1526d static: no SIGKILL, no timeout, the driver gets TERM and USR1 only"; fi
mkdir -p $W/models/tt_dit/tests/models/minimax_h3 $B/ttnn/ttnn $B/build_Release/lib $K $D/in/frames $D/models/minimax-h3 $F \
  $D/venv/bin $E/text_encoder $D/jobs || exit 3
echo $SHA > $W/COMMIT
for f in DONE-venv DONE-check DONE-parts DONE-flash-fl2va_bf16 tree-4c8f8bd1563f/pytest.ini in/frames/ex4-first.png in/frames/ex4-last.png \
  models/minimax-h3/model_index.json models/minimax-h3/text_encoder tt-metal-74d30a3909cd/ttnn/ttnn/_ttnn.so \
  tt-metal-74d30a3909cd/build_Release/lib/_ttnncpp.so models/flash/fl2va_bf16/config.json \
  models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json cache/dit/minimax-h3/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP; do : > $D/$f; done
echo '# READY1205' > $K/drive_flash1526.py; echo '{"mo": {}, "sc1": {}}' > $K/cases1526.json
(cd $W && sha256sum pytest.ini > $K/head.sha256) || exit 3
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
mkdir -p $E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16 || exit 3
: > $E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
# task 1649's stand-in driver; the body starts it under env -i, so its mode comes from a file beside it
sed -n "/^cat > \$D\/venv\/bin\/python <<'EOF'/,/^EOF/p" $P/t1649/dry1649.sh | sed -e '1d;$d' -e '2a . "$(dirname "$0")/dry.env"' > $D/venv/bin/python
grep -q '^m=\${DRY_MODE:-file}' $D/venv/bin/python || { echo "DRY: miss 1526d the stand-in of dry1649.sh was not found"; exit 1; }
chmod +x $D/venv/bin/python
run() {  # run <case> <mode> <driver's run s> <tenths of a second after the driver's start> <term|none> <rc> <log has> <log has not> [pipe] [s to the deadline]
  local c=$1 pid rc t0=$(date +%s) i=0 x=ok o=$D/$1.out J=$D/jobs/dry$1 l=$D/jobs/dry$1/flash.log drv
  mkdir -p $J; printf 'DRY_MODE=%s\nDRY_RUN_S=%s\n' $2 $3 > $D/venv/bin/dry.env
  if [ "${9:-}" = pipe ]; then T1467_T=$D T1467_JOB=dry$c T1467_JOBDIR=$J T1467_DEADLINE=$((t0 + ${10:-150})) bash $BODY off-mo > >(while [ ! -e $l ]; do sleep 0.2; done; sleep 1) 2> $o &   # the reader goes away 1 s after the driver's start
  else T1467_T=$D T1467_JOB=dry$c T1467_JOBDIR=$J T1467_DEADLINE=$((t0 + ${10:-150})) bash $BODY off-mo > $o 2>&1 &
  fi
  pid=$!
  while [ ! -e $l ] && [ $i -lt 600 ] && kill -0 $pid 2> /dev/null; do sleep 0.1; i=$((i + 1)); done   # the driver runs: the traps are set
  i=0; while [ $i -lt $4 ]; do sleep 0.1; i=$((i + 1)); done
  [ $5 != term ] || kill -TERM $pid
  wait $pid; rc=$?
  drv=$(ls $W/models/tt_dit/tests/models/minimax_h3 | grep -c drive_t1205)
  [ $rc = $6 ] || x="rc $rc, not $6"
  [ "$drv" = 0 ] || x="the driver copy was left"
  grep -qE '^=+ 1 (passed|skipped)' $l 2> /dev/null && grep -qF "$(tail -n 1 $l)" $ROOT/run.log || x="the driver's own end is not in run.log"
  if [ "${9:-}" != pipe ]; then grep -qE "$7" $o || x="the log lacks: $7"; grep -qE "$8" $o && x="the log has: $8"; fi
  if [ "$x" = ok ]; then
    echo "DRY: ok 1526d $c rc $rc, $(($(date +%s) - t0)) s; $(tail -n 1 $l | cut -c1-40); $(grep -oE 'the driver ended [0-9.]+ s after the stop' $o | head -n 1)"
  else
    miss=1; echo "DRY: miss 1526d $c: $x; rc $rc; $(tail -n 3 $o | cut -c1-200 | tr '\n' '|')"
  fi
}
SA='STOPPED on time, send it again: TERMED'
for c in $CASES; do case $c in
  A) run A file 30 30 term 7 "$SA" "SIGTERM to pid|SIGUSR1" ;;
  B) run B term 30 30 term 7 "4 s after the stop file: SIGTERM to pid" "SIGUSR1" ;;
  C) run C file 3 0 none 0 ": DONE flashoff-mo" "stopping the driver" ;;
  D) run D deaf 12 30 term 0 "SIGUSR1 for a stack dump, no SIGKILL from here" "SIGTERM to pid" ;;
  E) run E file 30 30 term 7 - - pipe ;;
  G) run G gate 30 5 term 7 "$SA" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  F) run F file 200 0 none 7 "stopping the driver by its stop file: STOPPED 25 s past the driver's deadline" "SIGTERM to pid|SIGUSR1|FAILED" "" 112 ;;
  *) echo "DRY: miss 1526d unknown case $c"; miss=1 ;;
esac; done
echo "DRY: 1526d $([ $miss = 0 ] && echo all ok || echo MISS)"
[ $miss != 0 ] || rm -rf $D
exit $miss
