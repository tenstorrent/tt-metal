#!/usr/bin/env bash
# fetch1661.sh, ON blx04: the route to qual1661.sh, which runs on the lane host's CPUs (never here, no device).
# Task 1633's fetch1633.sh brought the clips to blx04 and measured there; here the clips stay on the lane, the tools
# go to it, and only the table, the tool outputs and the look files come back.
#   fetch1661.sh push                  the tools to <lane>:$T/t1661/qual/tools (rsync --checksum, nice 19, no lock)
#   fetch1661.sh check <canvas>        under the lane's lock, seconds: the python, ffmpeg and CPUs qual1661.sh finds
#                                      there and which files each of the 6 clips has. Measures nothing.
#   fetch1661.sh run <canvas> [<seed>] ONE hold of the lane's lock (T1661_HOLD, 480 s): qual1661.sh for the canvas, or
#                                      for one seed of it. Exit 7 = not done in this hold: run the same command again
#                                      (every output that is there is skipped). Exit 75 = the lane is busy, stay off.
#   fetch1661.sh get <canvas> [all]    table, tool outputs, crop sheets, pair and page videos to
#                                      /home/smarton/fasth3/data/t1661/post/<label>/ (nice 19, no lock, about 0.4 MB/s);
#                                      all: also the absdiff and difference videos and the raw exports (VBench's input)
#   fetch1661.sh stop                  ends a qual1661.sh left running on the lane (after a dropped ssh)
# canvas: c768x1344 | c1536x672. Environment: T1661_LABEL (fl1661a5), T1661_BOX (yyz2-d30u08), T1661_PLACE
# (fractions | content: see canvas1661.py; content writes to <label>-content), T1661_HOLD, and for the lane
# T1661_PY, T1661_FFMPEG, T1661_CPUS, T1661_FONT (see qual1661.sh). Locks as chain1661.sh takes them.
# Exit: 0 done; 1 a tool failed (the table says which rows are n/a); 2 usage; 3 a file is missing; 4 ssh or rsync
# failed; 7 run again; 75 busy.
set -u
H=$(cd "$(dirname "$0")" && pwd)
BOX=${T1661_BOX:-yyz2-d30u08}; LABEL=${T1661_LABEL:-fl1661a5}; PLACE=${T1661_PLACE:-fractions}; HOLD=${T1661_HOLD:-480}
T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}; RQ=$T/t1661/qual
D=/home/smarton/fasth3/data/t1661; TP=/home/smarton/fasth3/tt-metal/tt-project
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
TTP=$(command -v ttp || echo $TP/harness/bin/ttp)
now() { TZ=America/Toronto date '+%H:%M:%S EST'; }
usage() { sed -n '2,19p' "$0"; exit 2; }
[[ $LABEL =~ ^[a-z][a-z0-9]*$ && $BOX =~ ^[a-z0-9-]+$ && $PLACE =~ ^(fractions|content)$ && $HOLD =~ ^[0-9]+$ ]] || usage
[ "$HOLD" -ge 60 ] && [ "$HOLD" -le 540 ] || { echo "T1661_HOLD: 60 to 540 s (one take of the lane is at most 570 s)"; exit 2; }
WL=$LABEL; [ $PLACE = fractions ] || WL=$LABEL-$PLACE      # qual1661.sh's folder name
ENV="T1661_ROOT=$T T1661_PLACE=$PLACE"
for v in T1661_PY T1661_FFMPEG T1661_CPUS T1661_FONT; do
    [ -z "${!v:-}" ] && continue
    [[ ${!v} =~ ^[A-Za-z0-9_./,-]+$ ]] || { echo "$v: a plain path or list, not ${!v}"; exit 2; }
    ENV="$ENV $v=${!v}"
done
canvas() { [[ ${1:-} =~ ^c[1-9][0-9]*x[1-9][0-9]*$ ]] || usage; }
held() {   # held <remote command>: run it on the lane while its lock is held; stay off a busy lane
    "$TTP" occupancy "$BOX" --step test > /dev/null 2>&1 || { echo "ttp occupancy $BOX --step test: busy, stay off ($(now))"; return 75; }
    "$TTP" lock --timeout 900 --step test "$BOX" -- $SSH "$BOX" "$1"
}

case ${1:-} in
push)
    S=$D/stage/qual-tools; rm -rf "$S.new"; mkdir -p "$S.new" || exit 3
    for f in "$H/qual1661.sh:." "$H/canvas1661.py:." $TP/t1345/measure1345.py:t1345 $TP/t1438/pulse1432.py:t1438 $TP/t1429/steps1429.py:t1429 \
        $TP/t1577/sway.py:t1577 $TP/t990/bgstab.py:t990 /home/smarton/chat-run/{method,cadence,perframe,bands,dark}.py:chat-run \
        /home/smarton/fasth3/private/sharp-chili/{crisp,crops,bands,lines}.py:sharp-chili; do
        [ -s "${f%:*}" ] || { echo "tool missing here: ${f%:*}"; exit 3; }
        mkdir -p "$S.new/${f##*:}" && cp -p "${f%:*}" "$S.new/${f##*:}/" || exit 3
    done
    rm -rf "$S" && mv "$S.new" "$S" || exit 3
    sum() { echo "cd $1 && find . -type f ! -path '*/__pycache__/*' | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum | cut -c1-16"; }
    want=$(bash -c "$(sum "$S")")
    $SSH "$BOX" "mkdir -p $RQ/tools" || exit 4
    nice -n 19 rsync -a --checksum --rsync-path="nice -n 19 rsync" -e "$SSH" "$S/" "$BOX:$RQ/tools/" || exit 4
    got=$($SSH "$BOX" "$(sum $RQ/tools)") || exit 4
    [ "$got" = "$want" ] || { echo "the tools on $BOX read $got, here $want (a file there that is not one of these?)"; exit 4; }
    echo "PUSHED $(find "$S" -type f | wc -l) tools to $BOX:$RQ/tools, hash $want ($(now))"
    ;;
check)
    canvas "${2:-}"
    held "env $ENV T1661_CHECK=1 nice -n 19 bash $RQ/tools/qual1661.sh $2 $LABEL"; rc=$?
    [ $rc = 255 ] && { echo "ssh to $BOX failed"; exit 4; }
    exit $rc
    ;;
run)
    canvas "${2:-}"; cv=$2; only=
    if [ -n "${3:-}" ]; then [[ $3 =~ ^4[234]$ ]] || usage; only="QUAL_ONLY='*-s$3'"; fi
    echo "RUN $cv${3:+ seed $3} of $WL on $BOX, one hold of at most $HOLD s ($(now))"
    # one qual1661.sh at a time there (run.lock); timeout ends it and its tools at the end of the hold
    held "mkdir -p $RQ/run && exec 9>> $RQ/run/run.lock && flock -n 9 || { echo 'a qual1661.sh runs there already'; exit 76; }
        env $ENV $only nice -n 19 timeout -k 15 $HOLD bash $RQ/tools/qual1661.sh $cv $LABEL > $RQ/run/$WL-$cv.out 2>&1; rc=\$?
        grep -a 'FAILED\|skip \|missing' $RQ/run/$WL-$cv.out | tail -n 8; tail -n 3 $RQ/run/$WL-$cv.out
        echo \"QUAL $cv rc=\$rc load1 \$(cut -d' ' -f1 /proc/loadavg) \$(TZ=America/Toronto date +%H:%M:%S) EST\"; exit \$rc"
    rc=$?
    case $rc in
        0) echo "RUN $cv done ($(now)): fetch1661.sh get $cv" ;;
        1) echo "RUN $cv ended, a tool FAILED ($(now)): the table is written, its n/a rows say which; log in $RQ/$WL/post/bal-vs-tab-$cv/log/" ;;
        124 | 137) echo "RUN $cv not done in this hold ($(now)): run the same command again"; exit 7 ;;
        75) echo "RUN $cv: the lane's lock was not free in 900 s ($(now))" ;;
        76) echo "RUN $cv: stay off until that one ends (or fetch1661.sh stop)"; exit 75 ;;
        255) echo "RUN $cv: ssh dropped ($(now)); the job there ends by itself within $HOLD s (fetch1661.sh stop ends it now)"; exit 4 ;;
        *) echo "RUN $cv rc=$rc ($(now))" ;;
    esac
    exit $rc
    ;;
get)
    canvas "${2:-}"; cv=$2; L=$D/post/$WL; mkdir -p "$L" || exit 3
    ex=(--exclude 'fr/' --exclude 'tmp/' --exclude '*.tmp*')
    [ "${3:-}" = all ] || ex+=(--exclude 'clips/' --exclude '*-absdiff.mp4' --exclude '*-diff.mp4')
    nice -n 19 rsync -a --partial --rsync-path="nice -n 19 rsync" -e "$SSH" "${ex[@]}" \
        "$BOX:$RQ/$WL/post/QUAL-bal-vs-tab-$cv.txt" "$BOX:$RQ/$WL/post/bal-vs-tab-$cv" "$L/" || { echo "GET $cv: rsync rc=$? (run it again: it goes on where it stopped)"; exit 4; }
    echo "GOT $cv in $L ($(du -sh "$L/bal-vs-tab-$cv" | cut -f1), $(now)): the table is $L/QUAL-bal-vs-tab-$cv.txt, the look files $L/bal-vs-tab-$cv/look/"
    grep -a '^ARM \|^NOT READ\|FAILED' "$L/QUAL-bal-vs-tab-$cv.txt" "$L/bal-vs-tab-$cv/log/qual.log" | cut -c1-400
    ;;
stop)
    echo 'stop: not kept (a kill by pattern); the hold ends a run by its own timeout'; exit 2
    ;;
*) usage ;;
esac
