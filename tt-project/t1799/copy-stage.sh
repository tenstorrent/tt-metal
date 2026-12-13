#!/bin/bash
# copy-stage.sh <alias> (task 1799): puts a copy of FastH3's checks stage of yyz2-c31u02 (/mnt/raid/smarton/fasth3-checks,
# 3.8 GB) on <alias> at the same path, through this host (no key or login on a box), then makes it usable: the box's
# own cpu-only mark, checks/ and the wrapper from here, the verify on the box, the stage record, the mirror base.
# Every slice starts only when bin/fasth3-checks-spill-pre --box <alias> passes (no FastH3 device job holds or waits on
# the box's lock, its load is under the line) and runs under the box's CPU lock, at nice 19 and idle io on the boxes,
# at most RATE bytes a second through the shared forward. A second call goes on where the first stopped.
# Exit 0: `COPY_STAGE_OK <alias>`. 75: the box stayed busy (run it again). 1: failed, with the reason.
set -u
A=${1:?usage: copy-stage.sh <alias>}
SRC=yyz2-c31u02
ROOT=/home/smarton/fasth3/tt-metal
H=$ROOT/tt-project/harness
T=/mnt/raid/smarton/fasth3-checks
TMP=/mnt/raid/smarton/tmp
F=$TMP/fasth3-checks-stage.t1799.tar.zst
CHUNK=${CHUNK:-67108864}  # short slices: a device job that asks for the box waits behind a slice's hold
TARGETS=${TARGETS:-yyz2-d30u08 yyz2-c21u08}
RATE=${RATE:-8388608}
MIN_FREE_GB=${MIN_FREE_GB:-50}
WAITS=${WAITS:-60}
K=${A#yyz2-}
S=$ROOT/tt-project/state/fasth3-checks-stage
SSH="$H/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
TTP=$H/bin/ttp
PATH=$H/bin:$PATH
stamp() { TZ=America/Los_Angeles date '+%H:%M:%S %Z'; }
say() { echo "copy-stage $A $(stamp): $*"; }

guard() {  # 0 once the box may take CPU work of ours; 75 when it stayed busy
    local n why
    for n in $(seq 1 "$WAITS"); do
        if why=$("$H/bin/fasth3-checks-spill-pre" --box "$A" 2>&1) && "$TTP" occupancy "$A" --step test > /dev/null 2>&1; then
            return 0
        fi
        say "not now (try $n of $WAITS): $(printf '%s' "$why" | tail -1 | cut -c1-200)"
        sleep 30
    done
    return 75
}
on() {  # on <seconds> <command>: one command on the box, under its CPU lock
    "$TTP" lock --cpu --timeout 120 "$A" -- timeout "$1" $SSH "$A" "$2" < /dev/null
}

[ -f "$S/$K.t1799-done" ] && { say "already done: $(cat "$S/$K.t1799-done")"; echo "COPY_STAGE_OK $A"; exit 0; }

# 1. the packed stage on the source box (once for every target), without its cpu-only mark and STAGE.txt
pack="set -e; mkdir -p $TMP; cd /mnt/raid/smarton; [ -s $F.sha256 ] || { nice -n 19 ionice -c3 tar --exclude=__pycache__ --exclude=fasth3-checks/cpu-only --exclude=fasth3-checks/STAGE.txt -cf - fasth3-checks | nice -n 19 zstd -6 -T4 -q -f -o $F.tmp && mv $F.tmp $F && sha256sum < $F | cut -d' ' -f1 > $F.sha256; }; stat -c %s $F; cat $F.sha256"
mkdir -p "$S"
if [ ! -s "$S/t1799-pack-ledger" ]; then
    "$TTP" machines change add "$SRC" "FastH3 task 1799: a packed copy of our checks stage in $F (under 3 GB), read by tt-project/t1799/copy-stage.sh while it copies the stage to ${TARGETS}; the script removes it after the last copy" \
        --undo "ssh $SRC 'rm -f $F $F.sha256 $F.tmp'" --expires 2026-12-15T23:59 > "$S/t1799-pack-ledger.tmp" 2>&1 \
        || { say "the ledger entry for the packed copy failed: $(tail -2 "$S/t1799-pack-ledger.tmp" | cut -c1-300)"; exit 1; }
    mv "$S/t1799-pack-ledger.tmp" "$S/t1799-pack-ledger"
fi
out=$(flock /tmp/fasth3-t1799-pack.lock "$TTP" lock --cpu --timeout 120 "$SRC" -- timeout 280 $SSH "$SRC" "$pack" < /dev/null 2>&1 | tail -2)
total=$(printf '%s\n' "$out" | head -1); sum=$(printf '%s\n' "$out" | tail -1)
case "$total:$sum" in *[!0-9]*:*|:*) say "pack failed: $out"; exit 1 ;; esac
[ ${#sum} = 64 ] || { say "pack failed: $out"; exit 1; }
say "packed on $SRC: $total bytes, sha256 ${sum:0:12}"

# 2. room, then the ledger entry before the first write on the box
guard || { say "the box stayed busy: nothing written"; exit 75; }
free=$(on 30 "mkdir -p $TMP && df -BG --output=avail /mnt/raid | tail -1 | tr -dc 0-9" | tail -1)
case $free in ''|*[!0-9]*) say "cannot read the free space on /mnt/raid: $free"; exit 1 ;; esac
need=$(( MIN_FREE_GB + 6 ))  # the stage (3.8 GB) and its packed copy (under 2 GB) at once
have=$(on 30 "[ -f $T/STAGE.txt ] && echo yes || echo no" | tail -1)  # written last, after a whole unpack
if [ "$have" != yes ] && [ "$free" -lt "$need" ]; then
    say "/mnt/raid has $free GB free: the stage would leave under $MIN_FREE_GB GB; nothing written"; exit 1
fi
say "/mnt/raid has $free GB free"
key=$(PYTHONDONTWRITEBYTECODE=1 python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from ttp import remotecheck; print(remotecheck.mirror_key(sys.argv[2], sys.argv[3]))' "$H/runtime" "$ROOT" origin/ltx-rt) || key=
case $key in ''|*[!0-9a-f]*) say "no mirror key"; exit 1 ;; esac
mkdir -p "$S"
if [ ! -s "$S/$K.t1799-ledger" ]; then
    "$TTP" machines change add "$A" "FastH3 task 1799: checks stage under $T (a copy of $SRC's, 3.8 GB) and the check mirror's base under $T/mirror (link ~/.tt-project/check-mirrors/$key.git), so FastH3's CPU-only checks spill here (the owner's words of 14:41 PST 12-13, ttproject's note 33d8fb86dd9101e8)" \
        --undo "ssh $A 'rm -rf $T $F.part; rm -f /home/smarton/.tt-project/check-mirrors/$key.git'; rm -f $S/$K.json $S/$K.mirror $S/$K.t1799-done" \
        --expires 2026-12-20T23:59 > "$S/$K.t1799-ledger.tmp" 2>&1 || { say "the ledger entry failed: $(tail -2 "$S/$K.t1799-ledger.tmp" | cut -c1-300)"; exit 1; }
    mv "$S/$K.t1799-ledger.tmp" "$S/$K.t1799-ledger"
    say "ledger: $(tail -1 "$S/$K.t1799-ledger" | cut -c1-200)"
fi

# 3. the packed stage to the box in slices, each from the byte the box already has
P=$F.part
if [ "$have" != yes ]; then
    stall=0
    while :; do
        size=$(on 30 "stat -c %s $P 2>/dev/null || echo 0" | tail -1)
        case $size in ''|*[!0-9]*) say "cannot read the size of $P: $size"; exit 1 ;; esac
        [ "$size" -ge "$total" ] && break
        guard || { say "the box stayed busy at byte $size of $total"; exit 75; }
        t0=$(date +%s)
        flock /tmp/fasth3-t1799-bridge.lock "$TTP" lock --cpu --timeout 120 "$A" -- timeout 250 bash -c \
            "$SSH $SRC 'tail -c +$(( size + 1 )) $F | head -c $CHUNK' < /dev/null | python3 $ROOT/tt-project/t1799/throttle.py $RATE | $SSH $A 'nice -n 19 ionice -c3 dd of=$P bs=1M seek=$size oflag=seek_bytes iflag=fullblock conv=notrunc status=none'"
        rc=$?
        new=$(on 30 "stat -c %s $P 2>/dev/null || echo 0" | tail -1)
        case $new in ''|*[!0-9]*) new=$size ;; esac
        say "slice rc $rc: $new of $total bytes ($(( (new - size) / ( $(date +%s) - t0 + 1 ) / 1024 )) KiB/s)"
        if [ "$new" -le "$size" ]; then
            stall=$(( stall + 1 )); [ "$stall" -ge 4 ] && { say "no progress in 4 slices"; exit 75; }
            sleep 20
        else
            stall=0
        fi
    done
    guard || { say "the box stayed busy before the unpack"; exit 75; }
    out=$(on 280 "set -e; [ \"\$(sha256sum < $P | cut -d' ' -f1)\" = $sum ] || { echo SHA_MISMATCH; exit 3; }; nice -n 19 ionice -c3 zstd -dc $P | nice -n 19 ionice -c3 tar -C /mnt/raid/smarton -xf -; printf '%s\n' 'FastH3 checks stage (task 1799): a copy of $SRC:$T (made 2026-12-08 16:39 PST from /home/smarton/fasth3/tt-metal at e2ba6bdc4077),' 'copied by tt-project/t1799/copy-stage.sh on $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M %Z')' 'undo: rm -rf $T' > $T/STAGE.txt; rm -f $P; echo UNPACK_OK" 2>&1 | tail -3)
    case $out in *UNPACK_OK*) say "unpacked" ;; *SHA_MISMATCH*) on 30 "rm -f $P"; say "the copy's sha256 differs: removed, run again"; exit 1 ;; *) say "unpack failed: $out"; exit 1 ;; esac
fi

# 4. the record (the source's stage passes the hook's check against this host today, and this is its copy), then the
#    stage tool's own tail: checks/ and the wrapper from here, the box's cpu-only mark, the verify on the box
guard || { say "the box stayed busy before the verify"; exit 75; }
"$H/bin/fasth3-checks-spill-pre" --box "$SRC" > /dev/null 2>&1; python3 - "$H" "$SRC" <<'EOF' || { say "the source's stage is no longer a copy of what this host runs: no record"; exit 1; }
import importlib.machinery, importlib.util, sys
p = sys.argv[1] + "/bin/fasth3-checks-spill-pre"
spec = importlib.util.spec_from_loader("pre", importlib.machinery.SourceFileLoader("pre", p))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.exit(1 if m.staged(sys.argv[2]) else 0)
EOF
[ -s "$S/$K.json" ] || "$H/bin/fasth3-checks-spill-pre" --record "$A" || { say "the record failed"; exit 1; }
"$H/bin/fasth3-checks-stage" "$A" --checks > "$S/$K.t1799-stage.log" 2>&1; rc=$?
if ! grep -q STAGE_OK "$S/$K.t1799-stage.log"; then
    [ "$rc" = 75 ] || rm -f "$S/$K.json"
    say "the stage tool ended with rc $rc: $(tail -3 "$S/$K.t1799-stage.log" | cut -c1-300)"
    [ "$rc" = 75 ] && exit 75
    exit 1
fi
say "verified: $(grep -m1 IMPORT_OK "$S/$K.t1799-stage.log" | cut -c1-120) / $(tail -1 "$S/$K.t1799-stage.log")"

# 5. the check mirror's base, kept under /mnt/raid/smarton (a link in ttp's mirror folder), its packs hard links of the seed
guard || { say "the box stayed busy before the mirror"; exit 75; }
out=$(on 60 "m=\$HOME/.tt-project/check-mirrors/$key.git; [ -e \"\$m\" ] || { mkdir -p \$HOME/.tt-project/check-mirrors $T/mirror/$key.git && ln -s $T/mirror/$key.git \"\$m\"; }; ls -ld \"\$m\" | cut -c1-200" 2>&1 | tail -1)
say "mirror folder: $out"
out=$("$H/bin/fasth3-checks-seed-mirror" "$A" 2>&1 | tail -2); rc=$?
case $out in *MIRROR_OK*) say "$(printf '%s' "$out" | tail -1 | cut -c1-240)" ;; *) say "the mirror base failed: $out"; exit 1 ;; esac

why=$("$H/bin/fasth3-checks-spill-pre" "$A" 2>&1); rc=$?
say "pre-hook for a run: rc $rc $(printf '%s' "$why" | tail -1 | cut -c1-200)"
end=$(on 30 "du -xsm $T | cut -f1; df -BG --output=avail /mnt/raid | tail -1 | tr -dc 0-9" 2>&1 | tail -2 | tr '\n' ' ')
echo "$(stamp) stage MB and free GB: $end" > "$S/$K.t1799-done"
say "done: stage MB and free GB on /mnt/raid: $end"
left=0; for t in $TARGETS; do [ -f "$S/${t#yyz2-}.t1799-done" ] || left=1; done
if [ "$left" = 0 ]; then
    "$TTP" lock --cpu --timeout 120 "$SRC" -- timeout 30 $SSH "$SRC" "rm -f $F $F.sha256 $F.tmp; ls $F 2>/dev/null | wc -l" < /dev/null 2>&1 | tail -1 > "$S/t1799-pack-removed"
    say "the packed copy on $SRC is removed (files left: $(cat "$S/t1799-pack-removed")); close its ledger entry: $(tail -1 "$S/t1799-pack-ledger" | cut -c1-120)"
fi
echo "COPY_STAGE_OK $A"
