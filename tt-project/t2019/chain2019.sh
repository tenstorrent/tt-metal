#!/bin/bash
# Task 2019, model-free chain after the two quality jobs (no device job of its own except the VBench device backend,
# which fasth3-score sends through the box's broker):
#   chain2019.sh <run dir with the detached jobs' rc files> <rc file of J1's copy> <rc file of J2's send>
# 1. waits for J1's copy, reads arm B (post2019.sh B), scores A and B (fasth3-score --device --list);
# 2. waits for J2, sends it once more under tag j2r if it ran out of time (rc 7: the done files resume it),
#    copies its folder, reads C and C2, scores them;
# 3. makes the tables again with the VBench rows; removes this task's clips from the box once their copy here
#    compares equal (own files only, no link, nothing outside the folder: the removal rule of message id 5106).
# Each step is safe to run again. Progress lines go to stdout (the detach log); state in $D/chain/.
set -u
ROOT=/home/smarton/fasth3/tt-metal
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
D=/home/smarton/fasth3/data/t2019
BOX=yyz2-c21u08
BQ=/mnt/raid/smarton/fasth3-c21u08/t2019
SEND=$ROOT/tt-project/harness/templates/broker-box/send.sh
SCORE=$ROOT/tt-project/harness/bin/fasth3-score
TTP=$ROOT/tt-project/harness/bin/ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15"
RUN=$1 PULL1=$2 J2RC=$3
mkdir -p $D/chain $D/score $D/out
say() { echo "$(date '+%H:%M:%S') chain2019: $*"; }
note() { "$TTP" progress report result --key "$1" "$2" > /dev/null 2>&1 || true; }

waitfile() { # <file> <seconds>: 0 once it exists
    local t=0
    while [ ! -s "$1" ] && [ $t -lt "$2" ]; do sleep 15; t=$((t + 15)); done
    [ -s "$1" ]
}
pull() { # <tag>: copy the job's folder here, 6 tries
    local i
    for i in 1 2 3 4 5 6; do
        rsync -a --partial --timeout=60 -e "$SSH" $BOX:$BQ/out/$1 $D/out/ && return 0
        sleep 20
    done
    return 1
}
unbox() { # <tag>: remove the job's folder from the box once the copy here compares equal
    local n
    n=$(rsync -a -c -n -i --timeout=120 -e "$SSH" $BOX:$BQ/out/$1 $D/out/ 2> /dev/null | grep -c '^>') || true
    [ "$n" = 0 ] || { say "unbox $1: $n file(s) differ or the compare failed: kept on the box"; return 1; }
    $SSH $BOX "bash -s $BQ/out/$1" > $D/chain/unbox-$1.txt 2>&1 << 'REMOTE'
p=$1
case $p in /mnt/raid/smarton/fasth3-c21u08/t2019/out/j[12]) ;; *) echo "not a folder of this task: $p"; exit 9 ;; esac
[ -d "$p" ] && [ ! -L "$p" ] || { echo "no folder $p"; exit 9; }
[ -z "$(find "$p" -xdev \( -type l -o ! -user "$(id -un)" \) -print -quit)" ] || { echo "a link or another user's file"; exit 9; }
[ "$(find "$p" -xdev | wc -l)" = "$(find "$p" | wc -l)" ] || { echo "a mount point inside"; exit 9; }
if command -v lsof > /dev/null && lsof +D "$p" 2> /dev/null | grep -q .; then echo "a process has a file open"; exit 9; fi
rm -rf "$p" || exit 9
df -m --output=avail /mnt/raid | tail -n 1
REMOTE
    if [ $? = 0 ]; then say "unbox $1: removed, free MiB $(tail -n 1 $D/chain/unbox-$1.txt)"
    else say "unbox $1: a check refused or no answer: kept on the box ($(tail -n 1 $D/chain/unbox-$1.txt | cut -c1-120))"; fi
}
scorelist() { # <job> <arm>...: the device-backend list of the arms' clips
    local job=$1 a f t
    shift
    : > $D/score/list-$job.txt.new
    for a in "$@"; do
        for f in $D/out/$job/$a/clip-$a-*.mp4; do
            [ -s "$f" ] || continue
            t=$(basename $f .mp4); t=${t#clip-}
            echo "$f t2019-$t - $D/score/$t.log" >> $D/score/list-$job.txt.new
        done
    done
    mv $D/score/list-$job.txt.new $D/score/list-$job.txt
    say "score $job: $(grep -c . $D/score/list-$job.txt) clip(s), device backend"
    $SCORE --device --list $D/score/list-$job.txt > $D/chain/score-$job.log 2>&1
    echo $? > $D/score/$job.rc
    say "score $job: exit $(cat $D/score/$job.rc), $(grep -l 'VB {' $D/score/*.log 2> /dev/null | wc -l) log(s) with rows"
}

# 1. J1
waitfile "$PULL1" 1500 || say "J1's copy has no rc after 25 min: reading what is here"
pull j1 || say "J1: the copy is not complete"
say "J1 here: A $(ls $D/out/j1/A 2> /dev/null | grep -c '^clip-'), B $(ls $D/out/j1/B 2> /dev/null | grep -c '^clip-') clips"
bash $HERE/post2019.sh B > $D/chain/post-B.log 2>&1
say "read B: exit $?"
note read-B "arm B read: $D/read/TABLE-B.txt"
scorelist j1 A B
note score-j1 "VBench device rows of arms A and B: exit $(cat $D/score/j1.rc)"

# 2. J2
if waitfile "$J2RC" 1800; then
    rc=$($SSH -n $BOX "cut -d' ' -f1 $BQ/rc/j2 2> /dev/null")
    say "J2: send rc $(cat $J2RC), job rc ${rc:-none}"
    if [ "${rc:-}" = 7 ] && [ ! -s $D/chain/j2r.sent ]; then
        date > $D/chain/j2r.sent
        say "J2 ran out of time: sent again as j2r (the done files resume it)"
        BROKER_BOX_QUIET=1 $SEND run $BOX 2019 j2r 570 "HyperFlow 8 start-picture clips with sound, arms C and C2: the rest" -- \
            bash $BQ/job/run2019-box.sh 570 j2 A:ex4,home:42,43,44:3:noexport C:ex4,home:42,43,44 C2:ex4,home:42,43,44 \
            > $D/chain/j2r.log 2>&1
        say "j2r: exit $?"
    fi
    pull j2 || say "J2: the copy is not complete"
    say "J2 here: C $(ls $D/out/j2/C 2> /dev/null | grep -c '^clip-'), C2 $(ls $D/out/j2/C2 2> /dev/null | grep -c '^clip-') clips"
    bash $HERE/post2019.sh C C2 > $D/chain/post-C.log 2>&1
    say "read C C2: exit $?"
    note read-C "arms C and C2 read: $D/read/TABLE-C.txt, TABLE-C2.txt"
    scorelist j2 C C2
    note score-j2 "VBench device rows of arms C and C2: exit $(cat $D/score/j2.rc)"
else
    say "J2 has no rc after 30 min"
fi

# 3. the tables with the VBench rows, then the box
bash $HERE/post2019.sh B C C2 > $D/chain/post-all.log 2>&1
say "tables: exit $?"
for t in j1 j2; do [ -d $D/out/$t ] && unbox $t; done
say "done"
