#!/bin/bash
# t1598, blx04 side, CPU only: a dry run of job1598.sh's stop loop (the f202 job body) with stand-ins, no device.
# A throw-away lane folder under /home/smarton/fasth3/data/t1598/dry gets a copy of the body, a stand-in for sulphur's
# idle check and a stand-in "python" that plays the driver (it opens nothing). The copy differs from the body by one
# line: the masked-chips refusal is taken out, because this shell's chips are masked and the stand-in opens none;
# the masking variable itself is never unset or changed.
# Cases: A users arrive (idle check says busy) -> YIELDED by the stop file; B the broker's SIGTERM and a driver that
# does not take the stop file -> SIGTERM after 4 s, TERMED; C the driver ends by itself -> DONE; D SIGTERM and a
# driver that ignores SIGTERM -> the body sends no SIGTERM (not caught), a SIGUSR1 at 8 s, never SIGKILL, and waits
# for the driver, which here ends its work by itself (DONE).
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1598/dry1598.sh      (prints one line per case, DRY: ok|miss)
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1598/dry
case $D in /home/smarton/fasth3/data/t1598/dry) rm -rf $D ;; esac
S=aaaaaaaaaaaa
mkdir -p $D/bin $D/in/frames $D/models/minimax-h3 $D/models/flash/fl2va_bf16 $D/venv/bin $D/tasks \
  $D/tree-$S/models/tt_dit/tests/models/minimax_h3 || exit 3
sed '/the chips are masked: not a broker job/d' $P/t1598/job1598.sh > $D/bin/job1598.sh
[ $(($(wc -l < $P/t1598/job1598.sh) - $(wc -l < $D/bin/job1598.sh))) = 1 ] || { echo "DRY: miss the copy differs by more than one line"; exit 1; }
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/cases.json in/frames/ex4-first.png \
  in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do : > $D/$f; done
echo '# READY1205' > $D/in/drive_flash.py; echo ${S}0000 > $D/tree-$S/COMMIT
printf 'HOST_S=%s\nIDLE=%s\nBUILD=dry\nSHA=%s0000\n' "$(hostname -s)" $D/idle-stub $S > $D/lane.env
printf '#!/bin/bash\n[ -e %s/busy ] && { echo "busy: a user job waits (stand-in)"; exit 1; }\necho idle; exit 0\n' $D > $D/idle-stub
cat > $D/venv/bin/python <<'EOF'
#!/bin/bash
# stand-in for the driver: DRY_MODE file = takes the stop file; term = only SIGTERM; deaf = ignores SIGTERM
end() { echo "T1205 stop: $1"; echo "===== 1 passed in 1.00s ====="; exit 0; }
case ${DRY_MODE:-file} in deaf) trap '' TERM ;; *) trap 'end SIGTERM' TERM ;; esac
trap 'echo "stand-in: stack dump asked"' USR1
n=0
while [ $n -lt $((${DRY_RUN_S:-30} * 5)) ]; do
  sleep 0.2 & wait $!; n=$((n + 1))
  [ "${DRY_MODE:-file}" = file ] && [ -e "$T1205_STOP_FILE" ] && end "stop file: $(head -c 80 "$T1205_STOP_FILE")"
done
: > "$T1205_ROOT/done"; echo "===== 1 passed in 1.00s ====="; exit 0
EOF
chmod +x $D/bin/job1598.sh $D/idle-stub $D/venv/bin/python
printf 'DRY_MODE=file\n' > $D/tasks/dry-file; printf 'DRY_MODE=term\n' > $D/tasks/dry-term
printf 'DRY_MODE=file\nDRY_RUN_S=3\n' > $D/tasks/dry-done; printf 'DRY_MODE=deaf\nDRY_RUN_S=12\n' > $D/tasks/dry-deaf
miss=0
run() {  # run <case> <tasks file> <after 3 s: busy|term|none> <RESULT must start with> <log must have> <log must not have>
  local c=$1 pid rc r t0=$(date +%s)
  rm -f $D/busy
  bash $D/bin/job1598.sh flash dry$c 150 dry-${c,,} wex,ex $2 > $D/$c.out 2>&1 &
  pid=$!
  sleep 3
  case $3 in busy) : > $D/busy ;; term) kill -TERM $pid ;; esac
  wait $pid; rc=$?
  r=$(cat $D/jobs/dry$c/RESULT 2> /dev/null)
  if [ $rc = 0 ] && [ "${r#$4}" != "$r" ] && grep -qE "$5" $D/$c.out && ! grep -qE "$6" $D/$c.out; then
    echo "DRY: ok $c rc $rc, $(($(date +%s) - t0)) s, RESULT ${r:0:60}; $(grep -oE 'the driver ended [0-9.]+ s after the stop' $D/$c.out)"
  else
    miss=1; echo "DRY: miss $c rc $rc, RESULT ${r:0:80}; $(tail -n 3 $D/$c.out | cut -c1-200 | tr '\n' '|')"
  fi
}
run A dry-file busy "YIELDED users first" "stopping the driver by its stop file: YIELDED" "SIGTERM to pid|SIGUSR1"
run B dry-term term "TERMED" "4 s after the stop file: SIGTERM to pid" "SIGUSR1"
run C dry-done none "DONE" "end dryC" "stopping the driver"
run D dry-deaf term "DONE" "SIGUSR1 for a stack dump, no SIGKILL from here" "SIGTERM to pid"
rm -f $D/busy
exit $miss
