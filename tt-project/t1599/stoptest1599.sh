#!/bin/bash
# t1599, blx04 side: the stop path of job1599.sh against a stub driver in a throw-away lane. No device, no box, no ssh.
#   stoptest1599.sh          six cases: the broker's SIGTERM, a driver that takes no stop for 10 s, a hold check busy
#                            after the open (two reads), before the open (one read), before the start (nothing started),
#                            and a SIGTERM that lands while the hold check hangs (the stop file must go out at once)
# The stub stands in for venv/bin/python: it waits for its stop file (T1205_STOP_FILE), records every signal it gets and
# ends by itself. Passing means: the stop went out as the stop file, SIGTERM only 4 s later, SIGUSR1 at 8 s, never
# SIGKILL (the stub would end with 137 and no "closed" line), and the body waited for the stub's own end.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; X=/home/smarton/fasth3/data/t1599/test/stoplane
rm -rf $X; mkdir -p $X/bin $X/in/frames $X/models/minimax-h3 $X/models/flash/fl2va_bf16 $X/venv/bin $X/shim $X/out \
  $X/tree-ba296b215de6/models/tt_dit/tests/models/minimax_h3 $X/build-f1d42f712847
# A worker's shell on blx04 has the chips masked (TT_VISIBLE_DEVICES set empty) and the body refuses that: case "masked"
# runs the body as it is; the other cases run a copy without that one line (the mask itself is never unset or changed).
echo $X > $X/LANE; cp $P/t1599/job1599.sh $X/bin/job1599-whole.sh; grep -v 'chips are masked: not a broker job' $P/t1599/job1599.sh > $X/bin/job1599.sh; chmod +x $X/bin/job1599.sh
[ $(($(wc -l < $P/t1599/job1599.sh) - $(wc -l < $X/bin/job1599.sh))) = 1 ] || { echo "stoptest: the masked-chips line was not exactly one line"; exit 2; }
echo ba296b215de6 > $X/tree-ba296b215de6/COMMIT
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/cases.json in/frames/ex4-first.png \
  in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json tree-ba296b215de6/pytest.ini; do : > $X/$f; done
printf '# READY1205\n# _stop_gate\n' > $X/in/drive_flash.py
printf '#!/bin/bash\necho OM-F3-GBH02\n' > $X/shim/hostname; chmod +x $X/shim/hostname
printf '#!/bin/bash\nv=$(cat %s/holdrc); [ $v = slow ] && { sleep 15; exit 0; }\nexit $v\n' $X > $X/holdstub; chmod +x $X/holdstub; echo 0 > $X/holdrc
printf 'route=broker\nhold=%s/holdstub\n' $X > $X/ROUTE
cat > $X/venv/bin/python <<'STUB'
#!/bin/bash
# the driver's stand-in: mode "take" ends 2 s after its stop file appears; mode "deaf" ignores it and ends after 14 s;
# mode "gate" is "take" without the line that says the device is open
X=$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")"); M=$(cat $X/stubmode); L=$X/stub.log
echo "start pid $$ mode $M stopfile ${T1205_STOP_FILE:-none}" > $L
trap 'echo "TERM at $(( $(date +%s) - S ))" >> $L' TERM
trap 'echo "USR1 at $(( $(date +%s) - S ))" >> $L' USR1
S=$(date +%s); n=0
[ $M = gate ] || echo "T1205 body: the device is open"
while :; do
  sleep 0.2; n=$((n + 1))
  if [ $M != deaf ] && [ -e "$T1205_STOP_FILE" ]; then echo "stop file seen at $(( $(date +%s) - S )): $(cat $T1205_STOP_FILE)" >> $L; sleep 2; break; fi
  [ $n -ge 70 ] && break
done
echo "closed at $(( $(date +%s) - S ))" >> $L; : > $T1205_ROOT/stopped
echo "===== 1 passed in 1.0s ====="
STUB
chmod +x $X/venv/bin/python
run() {  # <case> <stub mode> <what to do 3 s in> [the hold check's answer at the start]
  echo "--- case $1"; echo $2 > $X/stubmode; echo ${4:-0} > $X/holdrc; rm -f $X/stub.log
  PATH=$X/shim:$PATH $X/bin/job1599.sh flash $1 150 stoptest > $X/$1.log 2>&1 &
  B=$!; sleep 3; eval "$3"; wait $B; echo "body rc $?"
  grep -aE 'stopping|still runs|ended|RESULT|users first|hold check' $X/$1.log | cut -c1-200; cat $X/stub.log 2> /dev/null || echo "no stub.log: the driver was never started"
}
echo "--- case masked"; echo take > $X/stubmode; rm -f $X/stub.log
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "$TT_VISIBLE_DEVICES" ]; then
  PATH=$X/shim:$PATH $X/bin/job1599-whole.sh flash masked 150 stoptest > $X/masked.log 2>&1; echo "body rc $?"
  grep -a 'RESULT' $X/masked.log | cut -c1-200; [ -e $X/stub.log ] && echo "MISS: the driver was started" || echo "the driver was never started"
else echo "not run: this shell has no mask"; fi
run term take 'kill -TERM $B'
run deaf deaf 'kill -TERM $B'
run hold take 'echo 1 > $X/holdrc'
run early gate 'echo 1 > $X/holdrc'
run pre take ':' 1
run slow take 'echo slow > $X/holdrc; sleep 2.5; kill -TERM $B'
