#!/bin/bash
# Task 1736 (task 1700's rows1700.sh with this task's names): the picture rows of one pair of arms, with the tools running on the borrowed CPU host yyz2-c31u02 at
# nice 19 (never on blx04, never on a lane host). Run on blx04; no tty needed, so a detached chain can call it.
#   rows1736.sh <ARM label> <BASE label> <case>        case: ex4s-n243-f6-e (first + last), mos-n243-f6-t or sc1s-n243-f6-t (text)
#   rows1736.sh --stop <ARM label> <BASE label>        stop this pair's job on the CPU host (its own process group)
# It (1) stages the tools (task 1700's qual1700.sh and what it calls) under /mnt/raid/smarton/fasth3-t1736/tools by checksum,
# (2) sends the clips' inputs from <root>/out/<label>/ (the packed frames pack/<clip>.yuv.zst when there, else
# frames/<clip>.yuv compressed on the wire; the record, .rows.npy, .audio.npy), (3) starts qual1700.sh there
# (nohup, nice 19, CPUs 56-63, one pair at a time) and polls once a minute, (4) brings the table and the pair's
# folder (look pages, raw exports, tool outputs, logs) back to <root>/post/ on blx04.
# Resumable: run the same command again. Tools and clips already there are not sent again, a job still running is
# adopted, qual1700.sh skips every output it has, a pair whose table on blx04 lists the same seeds with nothing failed
# and every seed's pair and page ends at once (ROWS1700_FORCE=1 runs it anyway).
# Exit: 0 the table is on blx04 and no tool failed; 1 no table; 9 the table is there but lists a failed or skipped
# tool; 2 usage; 3 an input is missing; 4 the route failed (ssh, rsync); 5 the job vanished; 6 it ran past ROWS1700_MAX.
# Env: T1700_SEEDS ("44 42 43"; six: "44 42 43 46 47 48"), T1700_ROOT (/home/smarton/fasth3/data/flash-sol),
#      T1700_HOST (yyz2-c31u02), T1700_RD (/mnt/raid/smarton/fasth3-t1736; in place: <lane folder>/t1736), T1700_CPUS (56-63: keep 8 CPUs, the x264
#      export depends on the count), ROWS1700_PAR (5 rsync connections), ROWS1700_MAX (10800 s for the job).
# Every ssh and rsync runs under `ttp lock --shared <host>` with a timeout of at most 280 s (the route of task 1647's
# cpu1647.sh). Log: <root>/rows1700/<ARM>-vs-<BASE>/rows.log (in place on a lane: <ARM>-vs-<BASE>.lane/). On the CPU host only /mnt/raid/smarton/fasth3-t1736 is
# written: tools/, data/out/<label>/, data/view/, data/post/, run/ (<pair>.log, .pid, .DONE, .FAILED).
# In place on a lane (default off): ROWS1700_LANE=yyz2-d35u02 rows1736.sh <ARM> <BASE> <case>. The tools then run on
# the lane box itself (no host reaches another: every ssh and rsync starts on blx04) and the remote folder is its
# <lane folder>/t1736 (inside the lane folder, box rule 1; the only folder written there). The frames are not sent: the lane's own
# <lane folder>/out/<label>/frames/<clip>.yuv (else pack/<clip>.yuv.zst + .sha256) is linked into data/out and
# checked there, its latent rows (.rows.npy) and sound are linked too; only the records go from blx04. Python: $T1700_PY, else the checks venv, else the lane's own
# venv (it must import numpy, scipy, PIL, cv2). ffmpeg: $T1700_FFMPEG, else the cache path, else
# <remote folder>/ffmpeg/bin, staged from yyz2-c31u02 through <root>/rows1700/ffmpeg on blx04 when it
# is not there (under 200 MB). The job runs only while the lane's exclusive lock is held (the lane's gate1731.sh and `ttp occupancy <lane> --step test` first:
# 75 = stay off, exit 75); one hold is at most ROWS1700_HOLD (540) s: a job not done by then is stopped by the --stop
# path and the exit is 7 = run the same command again (qual1700.sh skips what it has). The outputs come back after
# the lock is released: the table and tool outputs, then the look pages (PNG), then the videos.
set -u
H=$(cd "$(dirname "$0")" && pwd)
SEEDS=${T1700_SEEDS:-44 42 43}
CPUS=${T1700_CPUS:-56-63}
LAB='^[a-z][a-z0-9-]*$'
CASES='^(ex4s|mos|sc1s)-n(243|124|362)-f[468]-[et]$'

if [ "${1:-}" = --remote ]; then   # on the CPU host, started by the local side below: unpack, then qual1700.sh
    ARM=$2; BASE=$3; CASE=$4; RD=$(cd "$H/.." && pwd); PAIR=$ARM-vs-$BASE; RUN=$RD/run
    rsay() { echo "$(TZ=America/Toronto date '+%F %T') remote $PAIR: $*"; }
    exec 9>> "$RUN/cpu.lock"; flock 9      # one pair at a time on the CPUs
    rsay "start, seeds $SEEDS, CPUs $CPUS, load $(cut -d' ' -f1-3 /proc/loadavg)"
    for l in "$ARM" "$BASE"; do
        for s in $SEEDS; do
            b=$l-$CASE-s$s; y=$RD/data/out/$l/frames/$b.yuv; z=$RD/data/out/$l/pack/$b.yuv.zst
            [ -s "$z" ] && ! [ -e "$y.ok" ] || continue
            mkdir -p "$(dirname "$y")"; t=$SECONDS
            nice -n 19 taskset -c "$CPUS" zstd -d -q -f -T4 -o "$y.tmp" "$z" || { rsay "FAILED zstd $b"; rm -f "$y.tmp"; echo "zstd $b" > "$RUN/$PAIR.FAILED"; exit 4; }
            want=$(cut -c1-64 "${z%.zst}.sha256" 2> /dev/null); got=$(nice -n 19 taskset -c "$CPUS" sha256sum "$y.tmp" | cut -c1-64)
            if [ -n "$want" ] && [ "$want" != "$got" ]; then
                rsay "FAILED sha256 $b: $got, wanted $want"; rm -f "$y.tmp"; echo "sha256 $b" > "$RUN/$PAIR.FAILED"; exit 4
            fi
            mv "$y.tmp" "$y" && echo "$got ${want:+checked}" > "$y.ok"
            rsay "unpacked $b $((SECONDS - t))s sha256 ${want:+equal}${want:-not given}"
        done
    done
    t=$SECONDS
    T1700_TOOLS=$RD/tools T1700_ROOT=$RD/data T1700_SEEDS="$SEEDS" T1700_CPUS="$CPUS" bash "$RD/tools/qual1700.sh" "$ARM" "$BASE" "$CASE"; rc=$?
    rsay "qual1700.sh rc=$rc in $((SECONDS - t))s, load $(cut -d' ' -f1-3 /proc/loadavg)"
    if [ $rc -eq 0 ] && [ -s "$RD/data/post/QUAL-$PAIR.txt" ]; then echo "rc 0 $((SECONDS - t))s" > "$RUN/$PAIR.DONE"; else echo "qual rc $rc" > "$RUN/$PAIR.FAILED"; fi
    exit $rc
fi

P=/home/smarton/fasth3/tt-metal/tt-project
HOST=${T1700_HOST:-yyz2-c31u02}; RD=${T1700_RD:-/mnt/raid/smarton/fasth3-t1736}
ROOT=${T1700_ROOT:-/home/smarton/fasth3/data/flash-sol}
SSH=$P/harness/bin/ssh; TTP=$P/harness/bin/ttp
NPAR=${ROWS1700_PAR:-5}; MAX=${ROWS1700_MAX:-10800}
LANE=${ROWS1700_LANE:-}; HELD=${ROWS1700_HELD:-}; HOLD=${ROWS1700_HOLD:-540}; RT=120; POLL=60
if [ -n "$LANE" ]; then   # in place on a lane (see the head); HELD = this is the part that runs under the lane's lock
    case $LANE in yyz2-d35u02) ;; *) echo "ROWS1700_LANE: yyz2-d35u02, not $LANE"; exit 2 ;; esac
    HOST=$LANE; LT=/mnt/raid/smarton/fasth3-${LANE#yyz2-}; RD=${T1700_RD:-$LT/t1736}
    [ -z "$HELD" ] || { RT=40; POLL=20; }
else HELD=; fi
MODE=run; [ "${1:-}" = --stop ] && { MODE=stop; shift; }
[ $# -ge 2 ] && [[ $1 =~ $LAB ]] && [[ $2 =~ $LAB ]] && [ "$1" != "$2" ] || { sed -n '2,5p' "$0"; exit 2; }
ARM=$1; BASE=$2; PAIR=$ARM-vs-$BASE; TAB=$ROOT/post/QUAL-$PAIR.txt
[[ $SEEDS =~ ^[0-9]+(\ [0-9]+)*$ ]] || { echo "T1700_SEEDS: seeds with one space between, not '$SEEDS'"; exit 2; }
UP=/mnt/raid/smarton; [ -z "$LANE" ] || UP=$LT   # in place: inside the lane folder only (box rule 1 of yyz2-d35u02)
[[ $RD =~ ^$UP/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "T1700_RD: a folder under $UP, not $RD"; exit 2; }
ST=$ROOT/rows1700/$PAIR${LANE:+.lane}; LOG=$ST/rows.log   # in place: a state folder of its own
mkdir -p "$ST" "$ROOT/post" || exit 3
say() { echo "$(TZ=America/Toronto date '+%F %T') rows1736 $PAIR: $*" | tee -a "$LOG"; }
lk() { if [ -n "$HELD" ]; then "$@"; else "$TTP" lock --shared "$HOST" -- "$@"; fi; }   # HELD: our own lock is held
rsh() { lk timeout $RT "$SSH" -n -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
rs() { lk timeout 280 nice -n 19 rsync -aL --partial-dir=.part --rsync-path="nice -n 19 rsync" -e "$SSH -o BatchMode=yes -o ConnectTimeout=15" "$@"; }
try() { local n=$1 i r; shift; for i in $(seq "$n"); do "$@" && return 0; r=$?; say "try $i of $n rc $r: ${*: -2}"; sleep 20; done; return 1; }
split() {   # <list of "bytes path"> <prefix>: $NPAR lists of about equal bytes (largest first, each to the lightest list)
    rm -f "$2".[0-9]*
    sort -rn "$1" | awk -v n="$NPAR" -v p="$2" '{ m = 1; for (i = 2; i <= n; i++) if (t[i] + 0 < t[m] + 0) m = i; t[m] += $1; sub(/^[0-9]+ /, ""); print > (p "." m) }'
}
par() {     # <prefix> <rsync arguments>: one rsync a list, all at once, each tried up to 8 times (a try resumes)
    local pre=$1 f p pids="" bad=0; shift
    for f in "$pre".[0-9]*; do [ -s "$f" ] || continue; ( try 8 rs --files-from="$f" "$@" ) > /dev/null 2>> "$LOG" & pids="$pids $!"; done
    for p in $pids; do wait "$p" || bad=1; done
    return $bad
}

if [ $MODE = stop ]; then
    out=$(rsh "cd $RD/run && p=\$(cat $PAIR.pid) && kill -TERM -- -\$p && echo STOPPED \$p || echo NOT-RUNNING") || { say "stop: no ssh"; exit 4; }
    say "stop: $out"; exit 0
fi
[ $# -eq 3 ] && [[ $3 =~ $CASES ]] || { echo "case: ex4s-n243-f6-e, mos-n243-f6-t or sc1s-n243-f6-t, not ${3:-}"; exit 2; }
CASE=$3; K=$(echo "$CASE" | sed -E 's/-f[468]-/-fx-/')
complete() {   # the table lists these seeds, nothing failed, every seed has its pair and its page
    local s
    [ -s "$TAB" ] && grep -qx "Seeds: $SEEDS\." "$TAB" && ! grep -q "^skipped or failed in the log" "$TAB" || return 1
    for s in $SEEDS; do [ -s "$ROOT/post/$PAIR/look/$K-s$s-pair.mp4" ] && [ -s "$ROOT/post/$PAIR/look/$K-s$s-page.mp4" ] || return 1; done
}
[ -z "${ROWS1700_FORCE:-}" ] && complete && { say "already there (seeds $SEEDS): $TAB"; exit 0; }
T0=$SECONDS
say "start: $CASE, seeds $SEEDS, host $HOST:$RD${LANE:+, in place on the lane}${HELD:+, under the lock of the lane}"
ffstage() {   # in place: yyz2-c31u02's ffmpeg (wrappers, binaries, their libraries) -> $ROOT/rows1700/ffmpeg -> the lane
    local c=$ROOT/rows1700/ffmpeg src=/mnt/raid/smarton/ttproject-cache/ffmpeg got
    if ! [ -s "$c.ok" ]; then
        got=$(HOST=yyz2-c31u02 try 3 rsh "cd $src && find bin lib \\( -type f -o -type l \\) -printf '%s %p\n'; echo 0 LISTED") && [[ $got == *LISTED* ]] || { say "no ffmpeg listing from yyz2-c31u02"; return 1; }
        grep -v ' LISTED$' <<< "$got" > "$ST/ffget"
        [ "$(awk '{ b += $1 } END { print int(b / 1e6) }' "$ST/ffget")" -lt "${ROWS1736_FF_MAX:-200}" ] || { say "the ffmpeg on yyz2-c31u02 is over ${ROWS1736_FF_MAX:-200} MB: not copied through blx04"; return 1; }
        mkdir -p "$c"; split "$ST/ffget" "$ST/ffget"
        HOST=yyz2-c31u02 par "$ST/ffget" --zc=zstd --zl=6 "yyz2-c31u02:$src/" "$c/" || { say "ffmpeg not fetched from yyz2-c31u02"; return 1; }
        cp "$ST/ffget" "$c.ok"
    fi
    (cd "$c" && find bin lib -type f -printf '%s %p\n') > "$ST/ffput"; split "$ST/ffput" "$ST/ffput"
    par "$ST/ffput" --zc=zstd --zl=6 "$c/" "$HOST:$RD/ffmpeg/" || { say "ffmpeg not sent to $HOST"; return 1; }
    try 3 rsh "$RD/ffmpeg/bin/ffmpeg -version > /dev/null 2>&1 && $RD/ffmpeg/bin/ffprobe -version > /dev/null 2>&1" || { say "the ffmpeg sent to $HOST does not run there"; return 1; }
    say "ffmpeg staged, $(awk '{ b += $1 } END { printf "%d MB", b / 1e6 }' "$ST/ffput"): $HOST:$RD/ffmpeg"
}
stage() {   # steps 1 to 3

# 1. what to send: per clip the record, the latent rows, the sound, and the frames (packed when a pack is there)
: > "$ST/small"; : > "$ST/pack"; : > "$ST/yuv"; miss=""
sz() { stat -L -c %s "$1"; }
for l in "$ARM" "$BASE"; do
    d=$ROOT/out/$l
    for s in $SEEDS; do
        b=$l-$CASE-s$s
        [ -s "$d/$b.json" ] || miss="$miss $l/$b.json"
        for f in $b.json $b.rows.npy frames/$b.audio.npy; do
            [ -z "$LANE" ] || [ "$f" = "$b.json" ] || continue   # in place: the lane's own latent rows and sound are linked there
            if [ -s "$d/$f" ]; then echo "$(sz "$d/$f") $l/$f" >> "$ST/small"; else say "not there, its first-pass row will be n/a: $l/$f"; fi
        done
        if [ -n "$LANE" ]; then :   # the frames stay on the lane: linked and checked there (the end of step 3)
        elif [ -s "$d/pack/$b.yuv.zst" ]; then
            echo "$(sz "$d/pack/$b.yuv.zst") $l/pack/$b.yuv.zst" >> "$ST/pack"
        elif [ -s "$d/frames/$b.yuv" ]; then
            echo "$(sz "$d/frames/$b.yuv") $l/frames/$b.yuv" >> "$ST/yuv"
        else miss="$miss $l/frames/$b.yuv"; fi
    done
done
[ -z "$miss" ] || { say "inputs missing under $ROOT/out:$miss"; exit 3; }

# 2. the tools, by checksum (links here, files there)
TS=$ROOT/rows1700/tools
mk() { mkdir -p "$(dirname "$TS/$2")" && ln -sfn "$1" "$TS/$2" && [ -s "$1" ] || { say "tool missing: $1"; exit 3; }; }
for f in qual1700.sh pulse1634c.py flicker1634c.py; do mk "$P/t1700/$f" "$f"; done; mk "$H/rows1736.sh" rows1736.sh
for f in t1345/measure1345.py t1438/pulse1432.py t1429/steps1429.py t1577/sway.py t990/bgstab.py t1538/measure1534.py; do mk "$P/$f" "$f"; done
for f in method.py cadence.py perframe.py bands.py dark.py chili/ex4-first.jpg; do mk "/home/smarton/chat-run/$f" "chat-run/$f"; done
for f in crisp.py crops.py bands.py lines.py; do mk "/home/smarton/fasth3/private/sharp-chili/$f" "sharp-chili/$f"; done
for f in ex4-first.png ex4-last.png; do mk "/home/smarton/fasth3/data/t1444/frames/$f" "frames/$f"; done
try 4 rsh "mkdir -p $RD/tools $RD/run $RD/data/out $RD/data/post" || { say "no ssh to $HOST"; exit 4; }
try 4 rs --checksum "$TS/" "$HOST:$RD/tools/" 2>> "$LOG" || { say "tools not staged"; exit 4; }

# 3. the clips: a pack is sent unless its frames are unpacked there already; everything else rsync skips by itself
have=$(try 4 rsh "cd $RD/data/out && ls -1 */frames/*.yuv.ok 2> /dev/null; echo LISTED") && [[ $have == *LISTED* ]] || { say "no listing from $HOST"; exit 4; }
: > "$ST/packsend"
while read -r n f; do
    y=${f/\/pack\//\/frames\/}; y=${y%.zst}
    grep -qxF "$y.ok" <<< "$have" && continue
    echo "$n $f" >> "$ST/packsend"
    [ -s "$ROOT/out/${f%.zst}.sha256" ] && echo "65 ${f%.zst}.sha256" >> "$ST/small"
done < "$ST/pack"
t=$SECONDS
cat "$ST/small" "$ST/packsend" > "$ST/send"; split "$ST/send" "$ST/send"
par "$ST/send" "$ROOT/out/" "$HOST:$RD/data/out/" || { say "clips not sent"; exit 4; }
if [ -s "$ST/yuv" ]; then   # no pack: the frames themselves, compressed on the wire
    split "$ST/yuv" "$ST/sendy"; par "$ST/sendy" --zc=zstd --zl=3 "$ROOT/out/" "$HOST:$RD/data/out/" || { say "frames not sent"; exit 4; }
fi
say "sent in $((SECONDS - t))s: $(awk '{ b += $1 } END { printf "%d MB packed", b / 1e6 }' "$ST/packsend"), $(awk '{ b += $1 } END { printf "%d MB frames", b / 1e6 }' "$ST/yuv"), $(wc -l < "$ST/small") small files"
[ -n "$LANE" ] || return 0
# in place: link the lane's own frames (else its pack), pick the python and the ffmpeg, check the CPUs
local q="" l s n p want=0
for l in "$ARM" "$BASE"; do for s in $SEEDS; do q="$q $l/$l-$CASE-s$s"; done; done
for p in ${CPUS//,/ }; do want=$((want + ${p#*-} - ${p%-*} + 1)); done
out=$(try 3 rsh "cd $RD/data/out && for c in $q; do l=\${c%%/*}; b=\${c#*/}; s=$LT/out/\$l; mkdir -p \$l/frames \$l/pack
    for f in \$b.rows.npy frames/\$b.audio.npy; do if [ -s \$s/\$f ]; then ln -sfn \$s/\$f \$l/\$f; else echo NOTTHERE \$l/\$f; fi; done
    if [ -s \$s/frames/\$b.yuv ]; then ln -sfn \$s/frames/\$b.yuv \$l/frames/\$b.yuv
    elif [ -s \$s/pack/\$b.yuv.zst ] && [ -s \$s/pack/\$b.yuv.sha256 ]; then ln -sfn \$s/pack/\$b.yuv.zst \$l/pack/\$b.yuv.zst; ln -sfn \$s/pack/\$b.yuv.sha256 \$l/pack/\$b.yuv.sha256
    else echo MISSING \$c; fi; done
    for p in ${T1700_PY:-/mnt/raid/smarton/fasth3-checks/venv/bin/python} $LT/venv/bin/python; do nice -n 19 \$p -c 'import numpy, scipy, PIL, cv2' 2> /dev/null && { echo PY \$p; break; }; done
    for d in ${T1700_FFMPEG:-/mnt/raid/smarton/ttproject-cache/ffmpeg/bin} $RD/ffmpeg/bin; do \$d/ffmpeg -version > /dev/null 2>&1 && \$d/ffprobe -version > /dev/null 2>&1 && { echo FF \$d; break; }; done
    echo CPUS \$(taskset -c $CPUS nproc 2> /dev/null); echo LISTED") && [[ $out == *LISTED* ]] || { say "no listing of the links from $HOST"; exit 4; }
! grep -q '^MISSING' <<< "$out" || { say "frames not on $HOST under $LT/out: $(grep '^MISSING' <<< "$out" | tr '\n' ' ')"; exit 3; }
! grep -q '^NOTTHERE' <<< "$out" || say "not on the lane, their first-pass rows will be n/a: $(grep '^NOTTHERE' <<< "$out" | cut -d' ' -f2 | tr '\n' ' ')"
RPY=$(sed -n 's/^PY //p' <<< "$out"); RFF=$(sed -n 's/^FF //p' <<< "$out"); n=$(sed -n 's/^CPUS //p' <<< "$out")
[ -n "$RPY" ] || { say "no python on $HOST that imports numpy, scipy, PIL, cv2 (T1700_PY names one)"; exit 3; }
[ "${n:-0}" = "$want" ] || { say "CPUs $CPUS: ${n:-0} of $want usable on $HOST (T1700_CPUS names others)"; exit 3; }
if [ -z "$RFF" ]; then ffstage || exit 4; RFF=$RD/ffmpeg/bin; fi
echo "T1700_PY='$RPY' T1700_FFMPEG='$RFF'" > "$ST/renv"
say "in place on $HOST: frames linked, python $RPY, ffmpeg $RFF, $n of CPUs $CPUS"
}
job() {   # step 4
local tmo=""
if [ -n "$HELD" ]; then tmo="timeout -s TERM $((HOLD - 60 - SECONDS))"; [ -s "$ST/renv" ] || { say "no $ST/renv: the stage part did not end"; exit 4; }; fi

# 4. the job: started unless this pair's job still runs there; polled once a minute
out=$(try 4 rsh "cd $RD/run && if [ -s $PAIR.pid ] && kill -0 \$(cat $PAIR.pid) 2> /dev/null; then echo RUNS; else rm -f $PAIR.DONE $PAIR.FAILED; T1700_SEEDS='$SEEDS' T1700_SHOW_ROOT='$ROOT' T1700_CPUS='$CPUS' ${HELD:+$(cat "$ST/renv")} nohup setsid nice -n 19 $tmo bash $RD/tools/rows1736.sh --remote $ARM $BASE $CASE >> $PAIR.log 2>&1 < /dev/null & echo \$! > $PAIR.pid; echo STARTED; fi") || { say "job not started"; exit 4; }
say "job on $HOST: $out"
t=$SECONDS; gone=0; nossh=0
while :; do
    sleep $POLL
    st=$(rsh "cd $RD/run && if [ -e $PAIR.DONE ]; then echo DONE \$(cat $PAIR.DONE); elif [ -e $PAIR.FAILED ]; then echo FAILED \$(cat $PAIR.FAILED); elif kill -0 \$(cat $PAIR.pid) 2> /dev/null; then echo RUNS \$(tail -n 1 $RD/data/post/$PAIR/log/qual.log 2> /dev/null | cut -c21-100); else echo GONE; fi" 2>> "$LOG") || st=NOSSH
    say "$((SECONDS - t))s $st"
    case $st in
        DONE*|FAILED*) break ;;
        GONE*) gone=$((gone + 1)); [ $gone -lt 2 ] || { say "the job is gone with no end marker: $HOST:$RD/run/$PAIR.log"; exit 5; } ;;
        NOSSH) nossh=$((nossh + 1)); [ $nossh -lt 10 ] || { say "no ssh for 10 polls; the job may still run"; exit 4; } ;;
        *) gone=0; nossh=0 ;;
    esac
    if [ -n "$HELD" ] && [ $SECONDS -ge $((HOLD - 90)) ]; then   # the hold is nearly over: the --stop path, then gone for sure
        say "$SECONDS s of the hold's $HOLD: stopping the job; the same command again resumes it"
        bash "$0" --stop "$ARM" "$BASE"
        rsh "sleep 5; p=\$(cat $RD/run/$PAIR.pid) && kill -0 -- -\$p 2> /dev/null && { kill -KILL -- -\$p; echo KILLED \$p; }; true" >> "$LOG" 2>&1
        exit 7
    fi
    [ $((SECONDS - t)) -lt "$MAX" ] || { say "over $MAX s; the job still runs there (rows1736.sh --stop $ARM $BASE stops it, the same command again adopts it)"; exit 6; }
done
JOB=$((SECONDS - t))
}
if [ -n "$HELD" ]; then   # under the lane's lock: the job only
    trap 'echo $SECONDS > "$ST/held"; say "the lane lock on $HOST was held $SECONDS s"' EXIT
    job; exit 0
fi
stage
if [ -n "$LANE" ]; then   # the job under the lane's exclusive lock, one hold of at most $HOLD s
    bash "$P/t1731/gate1731.sh" >> "$LOG" 2>&1 || { say "gate1731.sh: $HOST not now, stay off"; exit 75; }   # the lane's gate, as send1736.sh reads it
    "$TTP" occupancy "$HOST" --step test >> "$LOG" 2>&1; [ $? -ne 75 ] || { say "ttp occupancy $HOST --step test: 75, stay off"; exit 75; }
    t=$SECONDS; rc=75
    for _ in $(seq 20); do
        ROWS1700_HELD=1 "$TTP" lock --step test "$HOST" -- bash "$0" "$ARM" "$BASE" "$CASE"; rc=$?
        [ $rc -eq 75 ] || break
        say "the lock of $HOST is busy (75) after $((SECONDS - t)) s; again in 60 s"; sleep 60
    done
    JOB=$(cat "$ST/held" 2> /dev/null)
    [ $rc -eq 0 ] || { say "the held part ended rc $rc$([ $rc -eq 7 ] && echo ": run the same command again")"; exit $rc; }
else job; fi

# 5. back to blx04: the table and the pair's folder without its links and scratch
t=$SECONDS
got=$(try 4 rsh "cd $RD/data/post && { stat -c '%s %n' QUAL-$PAIR.txt; find $PAIR -type f -not -path '$PAIR/fr/*' -not -path '$PAIR/tmp/*' -printf '%s %p\n'; } 2> /dev/null; echo 0 LISTED") && [[ $got == *LISTED* ]] || { say "no listing of the outputs"; exit 4; }
grep -v ' LISTED$' <<< "$got" > "$ST/get"
if [ -n "$LANE" ]; then   # in place: the table and tool outputs, then the look pages, then the videos
    V='\.(mp4|mkv|mov|avi|webm|y4m|yuv)$'; I='\.(png|jpg)$'
    grep -vE "$V|$I" "$ST/get" > "$ST/geta"; grep -E "$I" "$ST/get" > "$ST/getb"; grep -E "$V" "$ST/get" > "$ST/getc"
    for x in a b c; do
        [ "$x" = c ] && [ -e "$ROOT/rows1700/NOVID" ] && { say "part c ($(wc -l < "$ST/getc") videos) stays on the lane: $ROOT/rows1700/NOVID exists; run again without it to fetch them"; continue; }
        split "$ST/get$x" "$ST/get$x"; par "$ST/get$x" "$HOST:$RD/data/post/" "$ROOT/post/" || say "not every output came back (run again to resume)"
        say "fetched part $x: $(wc -l < "$ST/get$x") files, $(awk '{ b += $1 } END { printf "%d MB", b / 1e6 }' "$ST/get$x"), $((SECONDS - t)) s"
    done
else
split "$ST/get" "$ST/get"
par "$ST/get" "$HOST:$RD/data/post/" "$ROOT/post/" || say "not every output came back (run again to resume)"
fi
try 2 rs "$HOST:$RD/run/$PAIR.log" "$ST/remote.log" 2>> "$LOG"
say "fetched in $((SECONDS - t))s: $(wc -l < "$ST/get") files, $(awk '{ b += $1 } END { printf "%d MB", b / 1e6 }' "$ST/get"); job $JOB s; whole run $((SECONDS - T0)) s"
[ -s "$TAB" ] || { say "NO TABLE: $TAB (remote log: $ST/remote.log)"; exit 1; }
say "table: $TAB"
say "look pages: $ROOT/post/$PAIR/look/"
[ -n "$LANE" ] && [ -e "$ROOT/rows1700/NOVID" ] && ! grep -q "^skipped or failed in the log" "$TAB" && exit 0
complete || { say "the table lists a failed or skipped tool, or a seed's pair or page is not there"; exit 9; }
exit 0
