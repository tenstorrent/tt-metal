#!/bin/bash
# t1442 post step, CPU only, idempotent: run it again whenever more clips exist.
#   bash post1442.sh
# For every finished clip of ours in /home/smarton/fasth3/data/t1442/out/{L,Lo,H}/ (lossless <name>.yuv + <name>.json;
# a warm-up clip has no .yuv and is skipped):
#   1. the one export, the same as task 1422's: raw x264 veryfast crf 17 mbtree=0 from the lossless frames
#      (t1345/measure1345.py export --arms raw) -> clips/<name>-raw.mp4, and its frame-difference video
#      (frame minus previous, abs per colour channel, x8) -> clips/<name>-diff.mp4
#   2. the measures of RULE.txt on that export: perframe.py (fur window), first.py (sign text, leaves), dark.py,
#      bgkept.py, cadence.py, method.py (chat-run's scripts, read only), t1334 rows, t1380 headdrop, extra1422.py
#   3. per seed, beside task 1422's clips of the same request and noise (S = srv-ex4fl-10-f4-eu-s<seed>, 50 =
#      v1n-ex4fl-10-f49-eu-s<seed>, read in place under /home/smarton/fasth3/private/fast-vs-full): thin lines
#      (sharp-chili crisp.py band c), the dip rows (series.py + dip1422.py, tpdip1422.py on lossless frames), the pulse
#      and held-step rows of task 1432's tool (pulse1432.py.used, one list per seed), PSNR/PCC pairs, side-by-side
#      videos, 2x crop sheets at 8/24/120 and the mean of the difference video
#   4. table1442.py -> TABLE.txt, ROWS-<arm>.txt, VERDICT.txt
#   5. colour1442.py + colourtable1442.py -> colour.jsonl, COLOUR.txt (addendum A6: saturation and chroma against
#      frame 0 and the start picture, fur grain on moving frames against as served)
# A clip whose lossless frames were deleted after its rows were written (disk order, message id 3804) keeps its rows:
# the steps that read lossless frames (export, extra1422.py, tpdip1422.py) run only for a clip that has no row yet.
# Results: /home/smarton/fasth3/private/eros-adapters/. Every CPU step runs through fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1442
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
DD=/home/smarton/fasth3/data/t1442
R=/home/smarton/fasth3/private/eros-adapters
R22=/home/smarton/fasth3/private/fast-vs-full   # task 1422's results: read only
D22=/home/smarton/fasth3/data/t1422             # task 1422's lossless clips: read only
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                   # the start picture the chat-run scripts were run with
SC=/home/smarton/fasth3/private/sharp-chili
FR=$DD/frames
M5=$T/t1345/measure1345.py
M4=$T/t1334/measure1334.py
PX=$T/t1361/pairs1361.py
HD=$T/t1380/headdrop1380.py
X=$T/t1422/extra1422.py
LOOK=$T/t1422/look1422.py
DIP=$T/t1422/dip1422.py
TPD=$T/t1422/tpdip1422.py
PULSE=/home/smarton/fasth3/private/pulse/adapters/pulse1432.py.used   # task 1432's tool, the copy as used
BOX=100,330,320,240
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,log,crops,pairs,pf-fur,first,dark,bgkept,cadence,method,series,pulse,look} "$DD/tmp"
exec 9>> "$R/log/post.lock"; flock 9    # one post run at a time
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post.log"; }

tool() {  # tool <folder> <env> <script in chat-run> <clip>
    local o="$R/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py|cadence.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {
    local o="$R/bgkept/$(basename "$1" .mp4).json" r
    [ -s "$o" ] && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
method() {
    local n; n=$(basename "$1" .mp4)
    [ -s "$R/method/$n.json" ] && return 0
    "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" "$R/method/$n.json.tmp" "$1" > "$R/method/$n.txt" 2>> "$R/log/method.err" </dev/null \
        && mv "$R/method/$n.json.tmp" "$R/method/$n.json" || { log "FAILED method $1"; rm -f "$R/method/$n.json.tmp"; }
}

# ---- per clip of ours
NAMES=
for j in "$DD"/out/L/*.json "$DD"/out/Lo/*.json "$DD"/out/H/*.json; do
    [ -s "$j" ] || continue
    n=$(basename "$j" .json); y=${j%.json}.yuv
    [ -s "$y" ] || [ -s "$R/clips/$n-raw.mp4" ] || continue   # lossless frames are deleted once the rows are written (message id 3804)
    grep -q '"error"' "$j" && continue
    case "$n" in *-ex4fl-10-*) first=$FR/ex4-first.png; last=$FR/ex4-last.png ;; *) continue ;; esac
    c=$R/clips/$n-raw.mp4
    if [ ! -s "$c" ]; then
        "$CPU" "$PY" -I "$M5" export "$y" "$first" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; continue; }
        log "exported $n"
    fi
    if [ ! -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$DD/tmp/$n-diff.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$DD/tmp/$n-diff.mp4" "$R/clips/$n-diff.mp4" || log "FAILED diff $n"
    fi
    rate=$(grep -o '"sampling_rate": [0-9]*' "$j" | grep -o '[0-9]*$')
    grep -qs "\"clip\": \"$n\"" "$R/extra.jsonl" || "$CPU" "$PY" -I "$X" extra "$R/extra.jsonl" "$n" "$y" "$first" "$last" "${j%.json}.aud.npy" "${rate:-0}" >> "$R/log/extra.log" 2>&1 </dev/null || log "FAILED extra $n"
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool first "T1442=1" first.py "$c"
    tool dark "T1442=1" dark.py "$c"
    tool cadence "T1442=1" cadence.py "$c"
    bg "$c"
    method "$c"
    grep -qs "\"$n-raw" "$R/rows.jsonl" || "$CPU" "$PY" -I "$M4" rows "$R" "$first" "$last" "$c" >> "$R/log/rows.log" 2>&1 </dev/null || log "FAILED rows $n"
    NAMES="$NAMES $n"
done

# ---- head shift in frames 1-8 (t1380's measure) over our clips, when the set grew
HEADS=; for n in $NAMES; do HEADS="$HEADS $n=$R/clips/$n-raw.mp4,$DD/out/${n%%-*}/$n.yuv"; done
if [ -n "$HEADS" ] && [ "$(cat "$R/headdrop.names" 2>/dev/null)" != "$NAMES" ]; then
    "$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" $HEADS >> "$R/log/headdrop.log" 2>&1 </dev/null && echo "$NAMES" > "$R/headdrop.names" || log "FAILED headdrop"
fi

# ---- per seed, beside task 1422's S and 49-forward clips
for seed in 44 42 43; do
    S=srv-ex4fl-10-f4-eu-s$seed; F=v1n-ex4fl-10-f49-eu-s$seed
    [ -s "$R22/clips/$S-raw.mp4" ] && [ -s "$R22/clips/$F-raw.mp4" ] || { log "seed $seed: task 1422's S or 49-forward export is missing"; continue; }
    mine=; sig=
    for a in L:4 Lo:4 H:8; do
        n=${a%%:*}-ex4fl-10-f${a#*:}-eu-s$seed
        [ -s "$R/clips/$n-raw.mp4" ] && { mine="$mine $n"; sig="$sig${a%%:*}"; }
    done
    [ -n "$mine" ] || continue
    # titles, clips, lossless frames
    ti=("S served low-step file, 4" "50-step file, 49"); cl=("$R22/clips/$S-raw.mp4" "$R22/clips/$F-raw.mp4")
    yu=("$D22/out/srv/$S.yuv" "$D22/out/v1n/$F.yuv"); nm=("$S" "$F")
    for n in $mine; do
        case "$n" in L-*) t="L 50-step + LightX2V, 4, speed defaults on" ;; Lo-*) t="Lo 50-step + LightX2V, 4, defaults off" ;; *) t="H 50-step + HyperFlow, 8" ;; esac
        ti+=("$t"); cl+=("$R/clips/$n-raw.mp4"); yu+=("$DD/out/${n%%-*}/$n.yuv"); nm+=("$n")
    done
    # thin lines: crisp.py keeps the labels it has and appends the new ones
    ca=(); for i in "${!nm[@]}"; do grep -qs "\"label\": \"${nm[$i]}\"" "$R/crisp.jsonl" || ca+=("${nm[$i]}=${cl[$i]}"); done
    [ ${#ca[@]} -eq 0 ] || env OMP_NUM_THREADS=4 "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" "$R/crisp.jsonl" "${ca[@]}" >> "$R/log/crisp.log" 2>&1 </dev/null || log "FAILED crisp seed $seed"
    if [ "$(cat "$R/log/seed-$seed.sig" 2>/dev/null)" != "$sig" ]; then
        ok=1
        # the dip rows on the export (band c in the eyes and head windows) and on lossless frames
        la=(); for i in "${!nm[@]}"; do la+=("${nm[$i]}=${cl[$i]}"); done
        for w in eyes:310,395,140,70 head:250,328,200,72; do
            env FRS=0-240 QUILL=${w#*:} "$CPU" "$PY" -I "$SC/series.py" "$PIC" "${la[@]}" > "$R/series/s$seed-${w%%:*}.txt.tmp" 2>> "$R/log/series.err" </dev/null \
                && mv "$R/series/s$seed-${w%%:*}.txt.tmp" "$R/series/s$seed-${w%%:*}.txt" \
                && "$PY" -I "$DIP" "$R/series/s$seed-${w%%:*}.txt" > "$R/series/dip-s$seed-${w%%:*}.txt" 2>> "$R/log/series.err" || { log "FAILED series $seed $w"; ok=0; }
        done
        ya=(); for i in "${!nm[@]}"; do grep -qs "\"name\": \"${nm[$i]}\"" "$R/series/hd-s$seed.jsonl" || { [ -s "${yu[$i]}" ] && ya+=("${yu[$i]}") || { log "no lossless frames left for the head-dip row of ${nm[$i]}"; ok=0; }; }; done
        [ ${#ya[@]} -eq 0 ] || { "$CPU" "$PY" -I "$TPD" "$FR/ex4-first.png" "${ya[@]}" > "$R/series/hd-s$seed.jsonl.tmp" 2>> "$R/log/tpdip.err" </dev/null \
            && cat "$R/series/hd-s$seed.jsonl.tmp" >> "$R/series/hd-s$seed.jsonl" && rm -f "$R/series/hd-s$seed.jsonl.tmp" || { log "FAILED tpdip $seed"; ok=0; }; }
        # pulse and held steps: task 1432's tool, one list per seed (the still mask is shared by the list's clips)
        P=$R/pulse/s$seed
        { echo "$S|ErosMax low-step file as served|4|$R22/clips/$S-raw.mp4"; echo "$F|ErosMax 50-step file alone|49|$R22/clips/$F-raw.mp4"
          for n in $mine; do case "$n" in L-*) echo "$n|50-step + LightX2V, defaults on|4|$R/clips/$n-raw.mp4" ;; Lo-*) echo "$n|50-step + LightX2V, defaults off|4|$R/clips/$n-raw.mp4" ;; *) echo "$n|50-step + HyperFlow|8|$R/clips/$n-raw.mp4" ;; esac; done; } > "$P-list.txt"
        rm -f "$P-rows.jsonl" "$P-rows.jsonl.mask.npy" "$P-held.jsonl"
        "$CPU" "$PY" -I -B "$PULSE" group "$P-rows.jsonl" "$P-list.txt" > "$R/log/pulse-s$seed.log" 2>&1 </dev/null \
            && "$PY" -I -B "$PULSE" table "$P-rows.jsonl" > "$P-table.txt" 2>> "$R/log/pulse-s$seed.log" \
            && "$PY" -I -B "$PULSE" summary "$P-rows.jsonl" > "$P-summary.txt" 2>> "$R/log/pulse-s$seed.log" \
            && "$CPU" "$PY" -I -B "$PULSE" held "$P-held.jsonl" "$P-list.txt" > "$P-held.txt" 2>> "$R/log/pulse-s$seed.log" </dev/null || { log "FAILED pulse $seed"; ok=0; }
        # looks: 2x crops of sign, leaves, fur and eyes at 8/24/120, the head at 0/4/8/12, the mean of the diff video
        ta=(); for i in "${!nm[@]}"; do ta+=("${ti[$i]}=${cl[$i]}"); done
        for w in sign:1150,300,192,192:8,24,120 leaves:0,270,192,192:8,24,120 fur:100,330,320,240:8,24,120 eyes:310,395,140,70:8,24,120 head:240,328,224,208:0,4,8,12; do
            wn=${w%%:*}; rest=${w#*:}
            env CROP_FRAMES=${rest#*:} BOX=${rest%%:*} ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex4-first.png" "$R/crops/s$seed-$wn.jpg" "${ta[@]}" >> "$R/log/crops.log" 2>&1 </dev/null || { log "FAILED crops $seed $wn"; ok=0; }
        done
        df=("$R22/clips/$S-diff.mp4" "$R22/clips/$F-diff.mp4"); for n in $mine; do df+=("$R/clips/$n-diff.mp4"); done
        "$CPU" "$PY" -I "$LOOK" mean "$R/look/s$seed-diffmean.jpg" 25 240 "${df[@]}" >> "$R/log/look.log" 2>&1 </dev/null || { log "FAILED look mean $seed"; ok=0; }
        [ $ok = 1 ] && echo "$sig" > "$R/log/seed-$seed.sig"
        log "seed $seed: rows and looks for arms '$sig'"
    fi
    # colour and fur grain (addendum A6): one row per arm and seed, kept
    co=(); for i in "${!nm[@]}"; do
        case "${nm[$i]}" in srv-*) a=S ;; v1n-*) a=50 ;; *) a=${nm[$i]%%-*} ;; esac
        grep -qs "\"arm\": \"$a\", \"seed\": $seed," "$R/colour.jsonl" || co+=("$a:$seed:${cl[$i]}")
    done
    [ ${#co[@]} -eq 0 ] || "$CPU" "$PY" -I -B "$D/colour1442.py" "$FR/ex4-first.png" "$R/colour.jsonl" "${co[@]}" >> "$R/log/colour.log" 2>&1 </dev/null || log "FAILED colour seed $seed"
    # same-noise pairs: PSNR and PCC against the 49-forward clip and against S; side-by-side videos
    for n in $mine; do
        a=${n%%-*}
        grep -qs "\"label\": \"$a-vs-50-s$seed\"" "$R/pairs.jsonl" || "$CPU" "$PY" -I "$PX" stats "$R" "$a-vs-50-s$seed" "$R22/clips/$F-raw.mp4" "$R/clips/$n-raw.mp4" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair $a 50 $seed"
        grep -qs "\"label\": \"$a-vs-S-s$seed\"" "$R/pairs.jsonl" || "$CPU" "$PY" -I "$PX" stats "$R" "$a-vs-S-s$seed" "$R22/clips/$S-raw.mp4" "$R/clips/$n-raw.mp4" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair $a S $seed"
        [ -s "$R/pairs/S-vs-$a-s$seed.mp4" ] || { "$CPU" "$PY" -I "$PX" video "$DD/tmp/S-vs-$a-s$seed.mp4" "S served low-step file, 4 forwards" "$R22/clips/$S-raw.mp4" "$a (50-step file + adapter)" "$R/clips/$n-raw.mp4" >> "$R/log/pairs.log" 2>&1 </dev/null \
            && mv "$DD/tmp/S-vs-$a-s$seed.mp4" "$R/pairs/S-vs-$a-s$seed.mp4" || log "FAILED pair video S $a $seed"; }
        [ -s "$R/pairs/50-vs-$a-s$seed.mp4" ] || { "$CPU" "$PY" -I "$PX" video "$DD/tmp/50-vs-$a-s$seed.mp4" "50-step file, 49 forwards" "$R22/clips/$F-raw.mp4" "$a (50-step file + adapter)" "$R/clips/$n-raw.mp4" >> "$R/log/pairs.log" 2>&1 </dev/null \
            && mv "$DD/tmp/50-vs-$a-s$seed.mp4" "$R/pairs/50-vs-$a-s$seed.mp4" || log "FAILED pair video 50 $a $seed"; }
    done
done

"$PY" -I "$D/table1442.py" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"
[ ! -s "$R/colour.jsonl" ] || { python3 -I -B "$D/colourtable1442.py" "$R/colour.jsonl" > "$R/COLOUR.txt.tmp" 2>> "$R/log/table.err" && mv "$R/COLOUR.txt.tmp" "$R/COLOUR.txt" || log "FAILED colour table"; }
# the times rows in the harness's form (parts per clip), and the check that an arm's change against S sits in the parts it changes
"$PY" -I "$D/ab1442.py" > "$R/ab.jsonl.tmp" 2>> "$R/log/table.err" && mv "$R/ab.jsonl.tmp" "$R/ab.jsonl" || log "FAILED ab rows"
if [ -s "$R/ab.jsonl" ]; then
    python3 "$T/harness/bin/fasth3_ab.py" table "$R/ab.jsonl" > "$R/TIMES-ab.txt" 2>> "$R/log/table.err" || log "FAILED ab table"
    for a in L Lo H; do
        ch="forwards,set-up"; [ "$a" = L ] || ch="forwards,set-up,decode device,decode joining,decode other"
        grep -q "\"arm\": \"$a\"" "$R/ab.jsonl" || continue
        python3 "$T/harness/bin/fasth3_ab.py" table "$R/ab.jsonl" --reconcile S "$a" "$ch" 2>> "$R/log/table.err" | "$T/harness/bin/fasth3-reconcile" > "$R/reconcile-$a.txt" 2>&1
        echo "rc ${PIPESTATUS[*]} (0 0: the clip's change against S sits in: $ch)" >> "$R/reconcile-$a.txt"
    done
fi
log "post step done: $(ls "$R/clips" 2>/dev/null | grep -c -- '-raw.mp4$') clips of ours exported"
