#!/bin/bash
# t1599, blx04 side: the stop path of job1599.sh against a stub driver in a throw-away lane. No device, no box, no ssh.
#   stoptest1599.sh          three cases: the broker's SIGTERM, a driver that takes no stop for 10 s, a busy hold check
# The stub stands in for venv/bin/python: it waits for its stop file (T1205_STOP_FILE), records every signal it gets and
# ends by itself. Passing means: the stop went out as the stop file, SIGTERM only 4 s later, SIGUSR1 at 8 s, never
# SIGKILL (the stub would end with 137 and no "closed" line), and the body waited for the stub's own end.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; X=/home/smarton/fasth3/data/t1599/test/stoplane
rm -rf $X; mkdir -p $X/bin $X/in/frames $X/models/minimax-h3 $X/models/flash/fl2va_bf16 $X/venv/bin $X/shim $X/out \
  $X/tree-ba296b215de6/models/tt_dit/tests/models/minimax_h3 $X/build-f1d42f712847
echo $X > $X/LANE; cp $P/t1599/job1599.sh $X/bin/; echo ba296b215de6 > $X/tree-ba296b215de6/COMMIT
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/cases.json in/frames/ex4-first.png \
  in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json tree-ba296b215de6/pytest.ini; do : > $X/$f; done
echo '# READY1205' > $X/in/drive_flash.py
printf '#!/bin/bash\necho OM-F3-GBH02\n' > $X/shim/hostname; chmod +x $X/shim/hostname
printf '#!/bin/bash\nexit $(cat %s/holdrc)\n' $X > $X/holdstub; chmod +x $X/holdstub; echo 0 > $X/holdrc
printf 'route=broker\nhold=%s/holdstub\n' $X > $X/ROUTE
cat > $X/venv/bin/python <<'STUB'
#!/bin/bash
# the driver's stand-in: mode "take" ends 2 s after its stop file appears; mode "deaf" ignores it and ends after 14 s
X=$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")"); M=$(cat $X/stubmode); L=$X/stub.log
echo "start pid $$ mode $M stopfile ${T1205_STOP_FILE:-none}" > $L
trap 'echo "TERM at $(( $(date +%s) - S ))" >> $L' TERM
trap 'echo "USR1 at $(( $(date +%s) - S ))" >> $L' USR1
S=$(date +%s); n=0
while :; do
  sleep 0.2; n=$((n + 1))
  if [ $M = take ] && [ -e "$T1205_STOP_FILE" ]; then echo "stop file seen at $(( $(date +%s) - S )): $(cat $T1205_STOP_FILE)" >> $L; sleep 2; break; fi
  [ $n -ge 70 ] && break
done
echo "closed at $(( $(date +%s) - S ))" >> $L; : > $T1205_ROOT/stopped
echo "===== 1 passed in 1.0s ====="
STUB
chmod +x $X/venv/bin/python
run() {  # <case> <stub mode> <what to do 3 s in>
  echo "--- case $1"; echo $2 > $X/stubmode; echo 0 > $X/holdrc; rm -f $X/stub.log
  PATH=$X/shim:$PATH $X/bin/job1599.sh flash $1 150 stoptest > $X/$1.log 2>&1 &
  B=$!; sleep 3; eval "$3"; wait $B; echo "body rc $?"
  grep -aE 'stopping|still runs|ended|RESULT' $X/$1.log | cut -c1-200; cat $X/stub.log
}
run term take 'kill -TERM $B'
run deaf deaf 'kill -TERM $B'
run hold take 'echo 1 > $X/holdrc'
