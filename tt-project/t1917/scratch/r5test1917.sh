#!/bin/bash
# task 1917: dry test of r5start1917.sh + r5chain1917.sh on the project host: no ssh, no ttp, no model (stand-ins on PATH).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
X=/home/smarton/fasth3/data/t1917/r5-test; rm -rf $X; mkdir -p $X/shim $X/T/bin $X/T/in/eros $X/T/in/fl $X/P $X/L $X/IN $X/Q
export TESTX=$X
cat > $X/shim/fakessh <<'E2'
#!/bin/bash
shift
case "$1" in *"/proc/stat"*) cat $TESTX/stat-a; echo ---; cat $TESTX/stat-b ;; *) exec bash -c "$1" ;; esac
E2
cat > $X/shim/ttp <<'E2'
#!/bin/bash
echo "ttp $*" | cut -c1-600 >> $TESTX/ttp.log
case "$1" in copy) a=("$@"); n=${#a[@]}; s=${a[n-2]#*:}; d=${a[n-1]#*:}; cp "$s" "$d" ;; esac
exit 0
E2
printf '#!/bin/bash\nexec /bin/sleep 1\n' > $X/shim/sleep
cat > $X/T/bin/cpu1917e.sh <<'E2'
#!/bin/bash
mkdir -p $T/$OUT; echo $$ > $T/$OUT/pid; echo "fake e: $OUT $DTYPE cpus $CPUS threads $THREADS ts ${TEXT_STATE:-none}"
/bin/sleep 4; echo x-$DTYPE > $T/$OUT/forward00.pt; echo "{}" > $T/$OUT/record.json; touch $T/$OUT/text-state.pt; exit 0
E2
cat > $X/T/bin/cpu1917.sh <<'E2'
#!/bin/bash
mkdir -p $T/$OUT; echo "fake fl: $OUT $DTYPE req $REQ frames $FRAMES stop-after ${STOP_AFTER:-none} ts ${TEXT_STATE:-none} $PROMPT $FIRST"
/bin/sleep 4; echo y > $T/$OUT/forward00.pt; echo "{}" > $T/$OUT/record.json; exit 10
E2
chmod +x $X/shim/*; cp tt-project/t1917/r5chain1917.sh $X/T/bin/; echo ts > $X/T/in/fl/text-state.pt; touch $X/T/stop
(cd $X/T && sha256sum bin/r5chain1917.sh bin/cpu1917e.sh) > $X/IN/stage.sums
python3 - <<'PY'
import os
X = os.environ["TESTX"]
for name, idle in (("a", 1000), ("b", 4000)):
    with open(f"{X}/stat-{name}", "w") as f:
        for c in range(64):
            busy = 2000 if (name == "b" and c in (25, 40)) else 0
            f.write(f"cpu{c} {busy} 0 0 {idle - busy // 2} 0 0 0 0 0 0\n")
PY
PATH=$X/shim:$PATH R5_T=$X/T R5_P=$X/P R5_L=$X/L R5_IN=$X/IN R5_Q=$X/Q R5_S=fakessh timeout 300 bash tt-project/t1917/r5start1917.sh $(date +%s) > $X/out.txt 2>&1
echo "rc $?"; cut -c1-330 $X/out.txt; echo "--- chain"; cat $X/T/detach/r5-*.log $X/T/detach/r5chain.rc | cut -c1-200; ls $X/L $X/Q/in 2>&1 | tr '\n' ' '; echo; grep -c . $X/ttp.log; ls $X/T/in/fl $X/T/stop 2>&1 | tr '\n' ' '
