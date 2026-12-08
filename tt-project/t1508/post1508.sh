#!/bin/bash
# post1508.sh <arm> [<arm> ...]   arms: ML ML3 2pL3 2pLs3 L4s   (task 1508; adapted from tt-project/t1442/postd1442.sh,
# l3rule1442.sh, post1442.sh and sha1442.sh with the fewest changes).
# Per arm and seed (44, 42, 43), for each kept clip of out/<label>/ (a .json without "error" and its .yuv):
#   the same raw export as every arm (x264 veryfast crf 17 mbtree=0, 24 fps), the diff video, t1334's rows, the head
#   dip on the export (t1380) and on lossless frames (tpdip1422.py), the colour row, RULE.txt's own measures
#   (first.py, perframe.py on the fur box, bgkept.py, crisp.py band c); per seed, from the same noise beside S, the
#   50-step clip and the arm beside it: the pulse (task 1432's tool, one still mask over the group), 2x crops of sign,
#   leaves, fur and eyes, the mean of the diff videos, the background-stability row (t990 bgstab.py against the dense
#   clip) and the playable pairs; then rule1508.py -> ROWS-<arm>.txt, times1508.py -> TIMES.txt, TABLE.txt,
#   BGSTAB.txt and FILES.txt.
# Arm ML3 lives in label folder ML and L4s in 2pLs3: the export is named after the arm through a link in tmp/.
# L4s seeds 44 and 42 are task 1442's arm Ls: its exports and rows.jsonl rows are read where they are; only the
# measures task 1442 never made for Ls (first, perframe, bgkept, crisp, the pulse group beside S, the colour row)
# are made from its exports, into round2/. Nothing is written outside round2/ and tmp/.
# Lossless frames of a clip are deleted once its rows are written and found (task 1442's convention). A rerun adds
# only what is new. Every CPU step runs through fasth3-cpu, one at a time. No scoring, no device.
set -u
[ $# -ge 1 ] || { echo "usage: post1508.sh <arm> [<arm> ...]   arms: ML ML3 2pL3 2pLs3 L4s" >&2; exit 2; }
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442; H=$T/t1508
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
DD=/home/smarton/fasth3/data/t1508                 # out/<label>/ (the render jobs write it) and tmp/ (scratch)
R1=/home/smarton/fasth3/private/eros-adapters      # task 1442's results (L, L3, Ls3, Ls): read only
R=/home/smarton/fasth3/private/eros-adapters/round2   # everything this script writes
R22=/home/smarton/fasth3/private/fast-vs-full      # task 1422's results (S = srv-..., 50 = v1n-...f49): read only
FR=/home/smarton/fasth3/data/t1442/frames          # the start and last picture: read only
M5=$T/t1345/measure1345.py; M4=$T/t1334/measure1334.py; LOOK=$T/t1422/look1422.py
HD=$T/t1380/headdrop1380.py; TPD=$T/t1422/tpdip1422.py; BGS=$T/t990/bgstab.py
PULSE=/home/smarton/fasth3/private/pulse/adapters/pulse1432.py.used
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg   # read only
SC=/home/smarton/fasth3/private/sharp-chili
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
BOX=100,330,320,240
YUVSIZE=$((243 * 1344 * 768 * 3 / 2))
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-
mkdir -p "$R"/{clips,log,crops,pulse,look,pairs,first,pf-fur,bgkept,bgstab,series} "$DD/tmp"
exec 9>> "$R/log/post.lock"; flock 9    # one post run at a time
export R1508=$R OUT1508=$DD/out
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post1508.log"; }
first=$FR/ex4-first.png; last=$FR/ex4-last.png

cfg() {  # cfg <arm>: LABEL (folder under out/), TOK (clip token), TW (the arm beside it), TWT (its token), FW, FN
    case "$1" in
        ML)    LABEL=ML;    TOK=ex4fl-10-f4-eu;   TW=L;   TWT=ex4fl-10-f4-eu; FW="Mystic on (4 forwards)"; FN=4 ;;
        ML3)   LABEL=ML;    TOK=ex4fl-10-f3-eu;   TW=L3;  TWT=ex4fl-10-f3-eu; FW="Mystic on (3 forwards)"; FN=3 ;;
        2pL3)  LABEL=2pL3;  TOK=ex4fl-10-f4r3-2e; TW=L3;  TWT=ex4fl-10-f3-eu; FW="(4 small + 3 full forwards)"; FN=7 ;;
        2pLs3) LABEL=2pLs3; TOK=ex4fl-10-f4r3-2e; TW=Ls3; TWT=ex4fl-10-f3-eu; FW="(4 small + 3 full forwards)"; FN=7 ;;
        L4s)   LABEL=2pLs3; TOK=ex4fl-10-f4-eu;   TW=L;   TWT=ex4fl-10-f4-eu; FW="(4 forwards + SDPA hifi2)"; FN=4 ;;
        *) return 1 ;;
    esac
    case "$TW" in L) TWF="(4 forwards)"; TWN=4 ;; *) TWF="(3 forwards)"; TWN=3 ;; esac
    case "$1" in ML|ML3) TWF="Mystic off $TWF" ;; esac
}
nm() {  # nm <arm> <seed>: N (clip name), CL (raw export), DF (diff video), OLD (1: task 1442's Ls clip, read only)
    case "$1:$2" in
        L4s:44|L4s:42) N=Ls-ex4fl-10-f4-eu-s$2; CL=$R1/clips/$N-raw.mp4; DF=$R1/clips/$N-diff.mp4; OLD=1 ;;
        *) N=$1-$TOK-s$2; CL=$R/clips/$N-raw.mp4; DF=$R/clips/$N-diff.mp4; OLD= ;;
    esac
}
tool() {  # tool <folder> <env> <script in chat-run> <clip>   (l3rule1442.sh's)
    local o="$R/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {
    local o="$R/bgkept/$(basename "$1" .mp4).json" r
    [ -s "$o" ] && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
pairvid() {  # pairvid <out> <left title> <left raw> <left diff> <right title> <right raw> <right diff>
    local o=$1 tmp tile box
    [ -s "$o" ] && return 0
    tmp=$DD/tmp/$(basename "$o"); tile="scale=640:366,format=yuv420p"
    box="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8"
    "$CPU" ffmpeg -v error -y -threads 4 -i "$3" -i "$4" -i "$6" -i "$7" -filter_complex \
        "[0:v]$tile,drawtext=$box:text='$2'[lt];[1:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of $2'[ld];[2:v]$tile,drawtext=$box:text='$5'[rt];[3:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of $5'[rd];[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]" \
        -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params mbtree=0 -r 24 -movflags +faststart "$tmp" </dev/null 2>> "$R/log/pairs.err" \
        && mv "$tmp" "$o" || { log "FAILED pair video $o"; rm -f "$tmp"; }
}

log "start: $*"
for A in "$@"; do
    cfg "$A" || { log "unknown arm $A (ML ML3 2pL3 2pLs3 L4s)"; continue; }
    have=; ca=()
    for s in 44 42 43; do
        nm "$A" "$s"
        if [ -z "$OLD" ]; then
            src=$DD/out/$LABEL/$LABEL-$TOK-s$s; j=$src.json; y=$src.yuv; ln=$DD/tmp/$N.yuv
            if [ ! -s "$CL" ]; then
                [ -s "$j" ] || continue    # not rendered yet
                grep -q '"error"' "$j" && { log "$N: its record carries an error, left out"; continue; }
                [ -s "$y" ] || { log "$N: no lossless frames and no export"; continue; }
                [ "$(stat -L -c %s "$y")" = "$YUVSIZE" ] || { log "$N: lossless frames are not 243 frames of 1344x768, left out"; continue; }
            fi
            [ ! -s "$y" ] || ln -sfn "$y" "$ln"
            if [ ! -s "$CL" ]; then
                "$CPU" "$PY" -I "$M5" export "$ln" "$first" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $N"; continue; }
                [ -s "$CL" ] || { log "FAILED export $N: no $CL"; continue; }
                log "exported $N"
            fi
            if [ ! -s "$DF" ]; then
                "$CPU" ffmpeg -v error -y -threads 4 -i "$CL" -vf "$DIFF" $X264 -an "$DD/tmp/$N-diff.mp4" </dev/null 2>> "$R/log/diff.err" \
                    && mv "$DD/tmp/$N-diff.mp4" "$DF" || log "FAILED diff $N"
            fi
            grep -qs "\"$N-raw" "$R/rows.jsonl" || "$CPU" "$PY" -I "$M4" rows "$R" "$first" "$last" "$CL" >> "$R/log/rows.log" 2>&1 </dev/null || log "FAILED rows $N"
            if [ -s "$ln" ]; then    # the two head-dip rows that read lossless frames
                grep -qs "\"name\": \"$N\"" "$R/series/hd-s$s.jsonl" || { "$CPU" "$PY" -I "$TPD" "$first" "$ln" > "$R/series/hd-s$s.jsonl.tmp" 2>> "$R/log/tpdip.err" </dev/null \
                    && cat "$R/series/hd-s$s.jsonl.tmp" >> "$R/series/hd-s$s.jsonl" || log "FAILED tpdip $N"; rm -f "$R/series/hd-s$s.jsonl.tmp"; }
                grep -qs "\"$N\": {" "$R/headdrop.json" || "$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" "$N=$CL,$ln" >> "$R/log/headdrop.log" 2>&1 </dev/null || log "FAILED headdrop $N"
            fi
            grep -qs "\"arm\": \"$A\", \"seed\": $s," "$R/colour.jsonl" || "$CPU" "$PY" -I -B "$D/colour1442.py" "$first" "$R/colour.jsonl" "$A:$s:$CL" >> "$R/log/colour.log" 2>&1 </dev/null || log "FAILED colour $N"
            if [ -s "$y" ]; then
                if [ -s "$CL" ] && [ -s "$DF" ] && grep -qs "\"$N-raw" "$R/rows.jsonl" && grep -qs "\"name\": \"$N\"" "$R/series/hd-s$s.jsonl" \
                    && grep -qs "\"$N\": {" "$R/headdrop.json" && grep -qs "\"arm\": \"$A\", \"seed\": $s," "$R/colour.jsonl"; then
                    rm -f "$y" "$ln"; log "$N: rows written and found, lossless frames deleted"
                else
                    log "$N: a row is missing, lossless frames kept"
                fi
            fi
        else
            [ -s "$CL" ] || { log "$N: task 1442's export is missing"; continue; }
            grep -qs "\"$N-raw" "$R1/rows.jsonl" || log "$N: no row in task 1442's rows.jsonl"
            grep -qs "\"arm\": \"$A\", \"seed\": $s," "$R/colour.jsonl" || "$CPU" "$PY" -I -B "$D/colour1442.py" "$first" "$R/colour.jsonl" "$A:$s:$CL" >> "$R/log/colour.log" 2>&1 </dev/null || log "FAILED colour $N"
        fi
        # RULE.txt's own measures (R1, R3, R4, R5), as l3rule1442.sh makes them
        tool first "T1442=1" first.py "$CL"
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$CL"
        bg "$CL"
        grep -qs "\"label\": \"$N\"" "$R/crisp.jsonl" || ca+=("$N=$CL")
        have="$have $s"
    done
    [ ${#ca[@]} -eq 0 ] || env OMP_NUM_THREADS=4 "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" "$R/crisp.jsonl" "${ca[@]}" >> "$R/log/crisp.log" 2>&1 </dev/null || log "FAILED crisp $A"
    [ -n "$have" ] || log "no $A clip yet"
    # ---- per seed, same noise: pulse, crops, diff mean, background row and pairs beside S, the 49-forward clip and $TW
    for s in $have; do
        nm "$A" "$s"
        S=srv-ex4fl-10-f4-eu-s$s; F=v1n-ex4fl-10-f49-eu-s$s; W=$TW-$TWT-s$s
        P=$R/pulse/$A-s$s
        if [ ! -s "$P-rows.jsonl" ]; then
            { echo "$S|ErosMax low-step file as served|4|$R22/clips/$S-raw.mp4"; echo "$F|ErosMax 50-step file alone|49|$R22/clips/$F-raw.mp4"
              echo "$W|$TW|$TWN|$R1/clips/$W-raw.mp4"; echo "$N|$A|$FN|$CL"; } > "$P-list.txt"
            "$CPU" "$PY" -I -B "$PULSE" group "$P-rows.jsonl.tmp" "$P-list.txt" > "$R/log/pulse-$A-s$s.log" 2>&1 </dev/null \
                && mv "$P-rows.jsonl.tmp" "$P-rows.jsonl" && { mv "$P-rows.jsonl.tmp.mask.npy" "$P-rows.jsonl.mask.npy" 2>/dev/null; "$PY" -I -B "$PULSE" table "$P-rows.jsonl" > "$P-table.txt" 2>> "$R/log/pulse-$A-s$s.log"; } || log "FAILED pulse $A s$s"
        fi
        ta=("S served, 4=$R22/clips/$S-raw.mp4" "$TW $TWF=$R1/clips/$W-raw.mp4" "$A $FW=$CL")
        for w in sign:1150,300,192,192:8,24,120 leaves:0,270,192,192:8,24,120 fur:100,330,320,240:8,24,120 eyes:310,395,140,70:8,24,120; do
            wn=${w%%:*}; rest=${w#*:}
            [ -s "$R/crops/$A-s$s-$wn.jpg" ] || env CROP_FRAMES=${rest#*:} BOX=${rest%%:*} ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$first" "$R/crops/$A-s$s-$wn.jpg" "${ta[@]}" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED crops $A $wn s$s"
        done
        [ -s "$R/look/$A-s$s-diffmean.jpg" ] || "$CPU" "$PY" -I "$LOOK" mean "$R/look/$A-s$s-diffmean.jpg" 25 240 "$R22/clips/$S-diff.mp4" "$R22/clips/$F-diff.mp4" \
            "$R1/clips/$W-diff.mp4" "$DF" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look mean $A s$s"
        grep -qs "^$A-s$s " "$R/bgstab/pairs.txt" || echo "$A-s$s $R22/clips/$F-raw.mp4 $CL" >> "$R/bgstab/pairs.txt"
        pairvid "$R/pairs/$A-s$s.mp4" "S served low-step file (4 forwards)" "$R22/clips/$S-raw.mp4" "$R22/clips/$S-diff.mp4" "$A $FW" "$CL" "$DF"
        case "$A" in ML|ML3) pairvid "$R/pairs/$A-vs-$TW-s$s.mp4" "$TW $TWF" "$R1/clips/$W-raw.mp4" "$R1/clips/$W-diff.mp4" "$A $FW" "$CL" "$DF" ;; esac
    done
    # ---- background stability against the dense 50-step clip of the same seed (bgstab.py skips the labels it has)
    todo=0; for s in $have; do grep -qs "\"label\": \"$A-s$s\"" "$R/bgstab/rows.jsonl" || todo=1; done
    [ "$todo" = 0 ] || "$CPU" "$PY" -I "$BGS" --pairs "$R/bgstab/pairs.txt" --out "$R/bgstab/rows.jsonl" >> "$R/log/bgstab.log" 2>&1 </dev/null || log "FAILED bgstab $A"
    "$PY" -I -B "$H/rule1508.py" rows "$A" > "$R/ROWS-$A.txt.tmp" 2>> "$R/log/post1508.log" && mv "$R/ROWS-$A.txt.tmp" "$R/ROWS-$A.txt" || log "FAILED rule rows $A"
    log "$A seeds '$have': rows in $R/ROWS-$A.txt, crops $R/crops/$A-s<seed>-{sign,leaves,fur,eyes}.jpg, diff mean $R/look/$A-s<seed>-diffmean.jpg, pairs $R/pairs/$A-s<seed>.mp4"
done
# ---- over all arms present: background table (S and L of task 1442 beside), seconds, the per-seed table
if [ -s "$R/bgstab/rows.jsonl" ]; then
    { grep -s -e '"label": "S-s' -e '"label": "L-s' "$R1/bgstab/rows.jsonl"; cat "$R/bgstab/rows.jsonl"; } > "$DD/tmp/bgstab-all.jsonl"
    "$PY" -I -B "$D/bgtable1442.py" "$DD/tmp/bgstab-all.jsonl" > "$R/BGSTAB.txt.tmp" 2>> "$R/log/post1508.log" && mv "$R/BGSTAB.txt.tmp" "$R/BGSTAB.txt" || log "FAILED bgtable"
fi
"$PY" -I -B "$H/times1508.py" > "$R/TIMES.txt.tmp" 2>> "$R/log/post1508.log" && mv "$R/TIMES.txt.tmp" "$R/TIMES.txt" || log "FAILED times"
"$PY" -I -B "$H/rule1508.py" table > "$R/TABLE.txt.tmp" 2>> "$R/log/post1508.log" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"
grep -h "low-res first stage does not run for" "$DD"/out/*/run.log 2>/dev/null | sort -u | while read -r l; do log "FALLBACK (the arm ran one pass): $l"; done
log "done: $*; sizes and sha256 in $R/FILES.txt"
# ---- FILES.txt: sha256 and size of every file under round2/ (sha1442.sh's line format)
rm -f "$R"/*.tmp
( cd "$R" && find . -type f ! -name FILES.txt ! -name FILES.txt.new ! -path ./log/post.lock | sort | while read -r f; do
      printf '%s  %s bytes  %s\n' "$("$CPU" sha256sum "$f" </dev/null | cut -d' ' -f1)" "$(stat -L -c %s "$f")" "${f#./}"
  done > FILES.txt.new && mv FILES.txt.new FILES.txt ) || log "FAILED FILES.txt"
du -sh "$DD/out" "$R" 2>/dev/null
