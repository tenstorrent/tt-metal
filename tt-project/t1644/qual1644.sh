#!/bin/bash
# Task 1622 (modelled on t1488/qual1488.sh), CPU only: the rows of tt-project/t1622/RULE-add-1622.txt for one cell,
# table floor ON against OFF from the same start noise, one seed (42, 43 or 44); task 1644's seeded copy of t1622/qual1622.sh, same tools and rule file. OFF plays qual1488's dense role, ON its sparse role.
#   qual1644.sh <cell> <seed>      cell: fl10-1536x672 | fl10-768x1344 | fl15-1536x672 | fl15-768x1344
# Reads   /home/smarton/fasth3/data/t1644/out/flashon-t1644-<cell>/ and .../flashoff-t1644-<cell>/ (clip
#         <label>-ex4s-z<size>-n<243|362>-f6-e-s<seed>: .json, .rows.npy, frames/<clip>.yuv, frames/<clip>.audio.npy,
#         results.jsonl, noise/*.json) and the fitted pictures /home/smarton/fasth3/data/t1622/frames/ex4-{first,last}-z<size>.png.
# Writes  work files under /home/smarton/fasth3/data/t1644/post/s<seed>/<cell>/ (looks: .../firstlast-rung-shapes/s<seed>/) and, for people,
#         /home/smarton/fasth3/private/flash/firstlast-rung-shapes/: QUAL-<cell>.txt (the table), per arm
#         <clip>-raw.mp4 (the raw export, the clip every tool reads), <clip>-raw-over-diff.mp4 (the same frames with
#         the difference video directly under them, labelled), <clip>-raw.txt (render date, box, commit);
#         <cell>-off-on.mp4 (OFF left, ON right, each over its difference video), <cell>-on-minus-off.mp4 and
#         <cell>-crops-{quills,eyes,chest}.png (2x, frames 8/24/120, rows start picture / OFF / ON).
# Order: (a) the valid-arm check (rule A2) and STOP if it fails; (b) first pass; (c) the rows of qual1488's table with
# rule A5's windows; (d) the background rows of A6; (e)-(g) the look files; (h) the table.
# One fasth3-cpu process at a time. A rerun skips every output that is there; a failed tool logs "FAILED <what>" and
# the script goes on (exit 1 at the end). No VBench here: fasth3-score.
# Tools: tt-project/t1622/tools/*1622.py are the copies rule A9 asks for (canvas and windows from the environment;
# tools/SELFCHECK.txt); cadence.py, dark.py, bands.py, bgkept.py and bgstab.py read the clip's size themselves.
# Test switches (the self-check uses them; leave unset for the real cells): QUAL1622_OUT, QUAL1622_POST,
# QUAL1622_PRIV = other roots for the arms, the work files and the look files. QUAL1622_FURROW=a9 judges line 4 on
# perframe.py's BOX call as rule A9 writes it instead of rule A5's box in canvas pixels (see the table's header).
# Launch: post1644.sh runs it per cell and seed through fasth3-cpu (one process, 4 threads, nice 19).
set -u
usage() { echo "usage: qual1644.sh <fl10-1536x672|fl10-768x1344|fl15-1536x672|fl15-768x1344> <42|43|44>"; exit 2; }
[ $# -eq 2 ] || usage
SEED=$2; case $SEED in 42|43|44) ;; *) usage ;; esac
CELL=$1
case $CELL in
    fl10-1536x672|fl10-768x1344) NF=243; WANT_ON=77824; WANT_OFF=82688 ;;
    fl15-1536x672|fl15-768x1344) NF=362; WANT_ON=113664; WANT_OFF=120320 ;;
    *) usage ;;
esac
SIZE=${CELL#*-}; W=${SIZE%x*}; H=${SIZE#*x}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
TOOLS=$T/t1622/tools
RULE=$T/t1622/RULE-add-1622.txt
OUT=${QUAL1622_OUT:-/home/smarton/fasth3/data/t1644/out}
R=${QUAL1622_POST:-/home/smarton/fasth3/data/t1644/post}/s$SEED/$CELL
PRIV=${QUAL1622_PRIV:-/home/smarton/fasth3/private/flash/firstlast-rung-shapes/s$SEED}
TAB=$PRIV/QUAL-$CELL.txt
FR=/home/smarton/fasth3/data/t1622/frames
FIRSTPIC=$FR/ex4-first-z$SIZE.png            # rule A3: "start picture" and "last picture" are the fitted PNGs
LASTPIC=$FR/ex4-last-z$SIZE.png
BOXNAME=${QUAL1622_BOX:-yyz2-c21u08}         # the box the two arms were rendered on (the lane job's)
COMMIT=${QUAL1622_COMMIT:-a29b7b89691c}      # the build's serve commit (rule A2)
FURROW=${QUAL1622_FURROW:-a5}
ON=flashon-t1644-$CELL; OFF=flashoff-t1644-$CELL
TOK=ex4s-z$SIZE-n$NF-f6-e-s$SEED
d=$OFF-$TOK; p=$ON-$TOK                      # d: OFF, the dense role; p: ON, the sparse role
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
# qual1488's DIFF, then one black frame put in front so that frame n of the difference video is |frame n - frame n-1|
# and it has as many frames as the clip (tblend alone gives one frame less)
DIFFN="$DIFF,setpts=N/(FRAME_RATE*TB),tpad=start=1:start_mode=add:color=black"
ONOFF='[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference:shortest=1,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
# perframe.py's BOX as rule A9 writes it (1344x768 units), run beside the A5 box
case $SIZE in 1536x672) A9BOX=100,313,320,313 ;; 768x1344) A9BOX=12,330,980,240 ;; *) A9BOX=100,330,320,240 ;; esac
# the side-by-side: column width so that the whole is 1280 px wide (landscape) or 768 px wide (portrait)
if [ "$W" -ge "$H" ]; then COLW=${QUAL1622_COLW:-640}; else COLW=${QUAL1622_COLW:-384}; fi
COLH=$(( H * COLW / W / 2 * 2 ))
STRIP=56                                      # the label strip above each picture: no label covers a pixel of a frame

miss=
for x in "$OUT/$OFF/$d.json" "$OUT/$OFF/frames/$d.yuv" "$OUT/$ON/$p.json" "$OUT/$ON/frames/$p.yuv" "$FIRSTPIC" "$LASTPIC" \
         "$TOOLS/windows1622.json" "$TOOLS/first1622.py" "$CPU" "$PY" "$FONT"; do [ -s "$x" ] || miss="$miss $x"; done
[ -z "$miss" ] || { echo "qual1644 $CELL s$SEED: missing:$miss"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,fr,first,steps,method,cadence,pf-fur,pf-fur-a9,bands,dark,bgkept,pulse,crisp,bg,bgviz,look,log,tmp/exp} "$PRIV" || exit 3
fail=0
log() { echo "$(TZ=America/Los_Angeles date '+%F %T') $*" | tee -a "$R/log/qual.log"; }

# so <kind> <out> <command...>: the command's stdout is the output.
# fo <kind> <out> <command...>: the command writes the file itself, at the argument that holds @TMP@.
# Both: skipped when <out> is there; written under tmp/ and moved; a failure logs FAILED and returns 1.
so() {
    local k=$1 o=$2 t=$SECONDS tmp; shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o")
    "$@" > "$tmp" 2>> "$R/log/$k.err" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; log "FAILED $k $(basename "$o")"; fail=1; return 1
}
fo() {
    local k=$1 o=$2 t=$SECONDS tmp a; local -a cmd=(); shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o"); rm -f "$tmp"
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    "${cmd[@]}" >> "$R/log/$k.log" 2>&1 </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; log "FAILED $k $(basename "$o")"; fail=1; return 1
}
raw() {  # raw <clip name>: the one export line of every clip (export1622.py export --arms raw) -> clips/<name>-raw.mp4
    local n=$1 t=$SECONDS got
    if [ ! -s "$R/clips/$n-raw.mp4" ]; then
        env CANVAS=$SIZE "$CPU" "$PY" -I "$TOOLS/export1622.py" export "$R/fr/$n.yuv" "$FIRSTPIC" "$R/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
            && [ -s "$R/tmp/exp/$n-raw.mp4" ] && mv "$R/tmp/exp/$n-raw.mp4" "$R/clips/$n-raw.mp4" && log "ok export $n $((SECONDS - t))s"
    fi
    [ -s "$R/clips/$n-raw.mp4" ] || { rm -f "$R/tmp/exp/$n-raw.mp4"; log "FAILED export $n"; fail=1; return 1; }
    # the export must be the canvas and the cell's frame count: every tool below trusts it
    got=$("$CPU" ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,nb_read_frames -of csv=p=0 "$R/clips/$n-raw.mp4" 2>> "$R/log/export.log" </dev/null)
    [ "$got" = "$W,$H,$NF" ] || { log "FAILED export $n: the raw export reads '$got', not $W,$H,$NF"; fail=1; return 1; }
}

log "qual start: cell $CELL, ON $ON against OFF $OFF, clip $TOK"

# the windows of this canvas (rule A5), from tools/windows1622.json
WINS=$("$CPU" "$PY" -I - "$TOOLS/windows1622.json" "$SIZE" 2>> "$R/log/windows.err" <<'EOF'
import json, re, sys
w = json.load(open(sys.argv[1]))[sys.argv[2]]
flat = {"W_TEXT": w["text"], "W_LEAVES": w["leaves"], "W_FUR": w["fur"], "W_SIGN": w["sign"], "W_EYES": w["crisp"]["eyes"], "W_QUILL": w["crisp"]["quill"],
        "W_HEAD": w["crisp"]["head"], "C_QUILLS": w["crops"]["quills"], "C_EYES": w["crops"]["eyes"], "C_CHEST": w["crops"]["chest"]}
W, H = [int(v) for v in sys.argv[2].split("x")]
for k, v in flat.items():
    assert re.fullmatch(r"\d+,\d+,\d+,\d+", v), (k, v)
    x, y, bw, bh = [int(t) for t in v.split(",")]
    assert bw > 0 and bh > 0 and x + bw <= W and y + bh <= H, f"{k} {v} is outside {W}x{H}"
    print(f"{k}={v}")
EOF
) || { log "STOP: no windows for $SIZE in $TOOLS/windows1622.json (log/windows.err)"; exit 3; }
W_TEXT=; W_LEAVES=; W_FUR=; W_SIGN=; W_EYES=; W_QUILL=; W_HEAD=; C_QUILLS=; C_EYES=; C_CHEST=
while IFS='=' read -r k v; do
    case $k in W_TEXT|W_LEAVES|W_FUR|W_SIGN|W_EYES|W_QUILL|W_HEAD|C_QUILLS|C_EYES|C_CHEST) printf -v "$k" '%s' "$v" ;; esac
done <<< "$WINS"
for k in W_TEXT W_LEAVES W_FUR W_SIGN W_EYES W_QUILL W_HEAD C_QUILLS C_EYES C_CHEST; do
    [ -n "${!k}" ] || { log "STOP: window $k not read from $TOOLS/windows1622.json"; exit 3; }
done
log "windows $SIZE: text $W_TEXT leaves $W_LEAVES fur $W_FUR sign $W_SIGN | crisp eyes $W_EYES quill $W_QUILL head $W_HEAD | crops quills $C_QUILLS eyes $C_EYES chest $C_CHEST"

# (a) the valid-arm check, first and on every run: the rung of each arm and the start noise of both
"$CPU" "$PY" -I "$TOOLS/first1622.py" valid "$OUT/$OFF/$d" "$OUT/$ON/$p" "$WANT_OFF" "$WANT_ON" "$SIZE" > "$R/tmp/valid.txt" 2>> "$R/log/valid.err" </dev/null
rc=$?
tee -a "$R/log/qual.log" < "$R/tmp/valid.txt"
if [ $rc -ne 0 ] || ! tail -n 1 "$R/tmp/valid.txt" | grep -q '"valid": true'; then
    rm -f "$R/valid.json"
    log "STOP: the pair of cell $CELL is not valid (rule A2: ON must show rung $WANT_ON, OFF rung $WANT_OFF, the start-noise sha256 equal, the frames $SIZE): no row is measured. See the NOT VALID lines above; log/valid.err."
    exit 4
fi
tail -n 1 "$R/tmp/valid.txt" > "$R/valid.json"
log "valid: OFF rung $WANT_OFF, ON rung $WANT_ON, start noise equal, frames $SIZE"

# (b) first pass; frames and sound under the name steps1622.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
for a in "$OFF" "$ON"; do ln -sf "$OUT/$a/frames/$a-$TOK.yuv" "$R/fr/$a-$TOK.yuv"; ln -sf "$OUT/$a/frames/$a-$TOK.audio.npy" "$R/fr/$a-$TOK.aud.npy"; done
so first "$R/first/$TOK.json" "$CPU" "$PY" -I "$TOOLS/first1622.py" first "$OUT/$OFF/$d" "$OUT/$ON/$p"
# (c) frame 0 and the last frame against the fitted pictures (line 7), PCC of frames; OFF against itself, ON against OFF
fo steps "$R/steps/$d.json" env CANVAS=$SIZE "$CPU" "$PY" -I "$TOOLS/steps1622.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" "$FIRSTPIC" "$LASTPIC"
fo steps "$R/steps/$p.json" env CANVAS=$SIZE "$CPU" "$PY" -I "$TOOLS/steps1622.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" "$FIRSTPIC" "$LASTPIC"
exported=1
raw "$d" || exported=0
raw "$p" || exported=0
cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
if [ $exported = 1 ]; then
    for n in "$d" "$p"; do
        c=$R/clips/$n-raw.mp4
        arm=ON; [ "$n" = "$d" ] && arm=OFF
        echo "$n|HyperFlow Flash $arm f6|6|$c" > "$R/tmp/pulse.$n.list"
        fo pulse "$R/pulse/$n.jsonl" env CANVAS=$SIZE FUR=$W_FUR SIGN=$W_SIGN "$CPU" "$PY" -I "$TOOLS/pulse1622.py" read @TMP@ "$R/tmp/pulse.$n.list"
        fo method "$R/method/$n-raw.json" env WIN_TEXT=$W_TEXT WIN_LEAVES=$W_LEAVES "$CPU" "$PY" -I "$TOOLS/method1622.py" "$FIRSTPIC" @TMP@ "$c"
        so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
        so pf-fur "$R/pf-fur/$n-raw.txt" env BOXPX=$W_FUR MARGIN=16 "$CPU" "$PY" -I "$TOOLS/perframe1622.py" "$FIRSTPIC" "$c"
        so pf-fur-a9 "$R/pf-fur-a9/$n-raw.txt" env BOX=$A9BOX MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$FIRSTPIC" "$c"
        so bands "$R/bands/$n-raw.txt" env MARGIN=16 "$CPU" "$PY" -I "$CHAT/bands.py" "$FIRSTPIC" "$c"
        so dark "$R/dark/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$FIRSTPIC" "$c"
        # (d) background, rule A6
        so bgkept "$R/bgkept/$n-raw.json" "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c"
    done
    fo crisp "$R/crisp/$TOK.jsonl" env CANVAS=$SIZE "WIN=eyes:$W_EYES;quill:$W_QUILL;head:$W_HEAD" "$CPU" "$PY" -I "$TOOLS/crisp1622.py" "$FIRSTPIC" @TMP@ "OFF=$cd" "ON=$cp"
    echo "$TOK $cd $cp" > "$R/tmp/bg.$TOK.pairs"      # bgstab: OFF as its dense clip, ON as its arm
    fo bg "$R/bg/$TOK.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$TOK.pairs" --out @TMP@ --viz "$R/bgviz"

    # (e) per arm: the raw export itself, and the same lossless frames with the difference video directly under them.
    # One x264 pass from the lossless frames (veryfast crf 17 mbtree=0, no filter on the picture: the label sits in
    # a strip above it); render date, box and commit in the strip and in <clip>-raw.txt.
    "$CPU" "$PY" -I "$TOOLS/first1622.py" labels "$OUT/$OFF/$d" "$OUT/$ON/$p" "$CELL" "$BOXNAME" "$COMMIT" "$R/tmp" >> "$R/log/labels.log" 2>&1 </dev/null \
        || { log "FAILED labels"; fail=1; }
    txt="fontfile=$FONT:fontcolor=white:x=8"
    for n in "$d" "$p"; do
        arm=ON; [ "$n" = "$d" ] && arm=OFF
        [ -s "$R/tmp/$arm.l1.txt" ] && [ -s "$R/tmp/$arm.l2.txt" ] && [ -s "$R/tmp/$arm.side.txt" ] || { log "FAILED look $n: no label text"; fail=1; continue; }
        fo rawcopy "$PRIV/$n-raw.mp4" cp "$R/clips/$n-raw.mp4" @TMP@
        fo stack "$PRIV/$n-raw-over-diff.mp4" "$CPU" ffmpeg -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s "$SIZE" -framerate 24 -i "$R/fr/$n.yuv" -filter_complex \
            "[0:v]split[c][x];[x]$DIFFN[dv];[c]pad=$W:$((H + STRIP)):0:$STRIP:black,drawtext=textfile=$R/tmp/$arm.l1.txt:$txt:y=6:fontsize=20,drawtext=textfile=$R/tmp/$arm.l2.txt:$txt:y=32:fontsize=16[cl];[cl][dv]vstack=inputs=2" \
            $X264 -an @TMP@
        if [ -s "$PRIV/$n-raw.mp4" ] && [ -s "$PRIV/$n-raw-over-diff.mp4" ] && [ ! -s "$PRIV/$n-raw.txt" ]; then
            { cat "$R/tmp/$arm.side.txt"
              echo "export: raw, from the lossless frames ($SIZE yuv420p, 24 fps), no filter: ffmpeg $X264 -an"
              echo "difference video: frame minus the frame before, absolute, x8 (black at frame 0), directly under the colour video, from the same lossless frames"
              echo "files: $n-raw.mp4 (the raw export every tool read), $n-raw-over-diff.mp4 (colour over difference, label strip of $STRIP px on top)"
              sha256sum "$PRIV/$n-raw.mp4" "$PRIV/$n-raw-over-diff.mp4" | sed "s|$PRIV/||"
            } > "$R/tmp/$n-raw.txt" && mv "$R/tmp/$n-raw.txt" "$PRIV/$n-raw.txt"
        fi
    done
    # (f) one side-by-side: OFF left, ON right, each over its difference video, from the two raw exports, scaled
    lab="fontfile=$FONT:fontcolor=white:x=8"
    col() {  # col <input index> <arm> <out pad>: label strip, the clip scaled to the column, its difference video beneath
        echo "[$1:v]split[c$1][x$1];[x$1]$DIFFN,scale=$COLW:$COLH:flags=area[d$1];[c$1]scale=$COLW:$COLH:flags=lanczos,pad=$COLW:$((COLH + STRIP)):0:$STRIP:black,drawtext=textfile=$R/tmp/$2.l1.txt:$lab:y=6:fontsize=$3,drawtext=textfile=$R/tmp/$2.l2.txt:$lab:y=32:fontsize=$4[l$1];[l$1][d$1]vstack=inputs=2[v$1]"
    }
    if [ "$COLW" -ge 600 ]; then f1=18; f2=14; else f1=13; f2=11; fi
    [ -s "$R/tmp/OFF.l1.txt" ] && [ -s "$R/tmp/ON.l1.txt" ] && \
        fo sbs "$PRIV/$CELL-off-on.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$cd" -i "$cp" -filter_complex \
            "$(col 0 OFF $f1 $f2);$(col 1 ON $f1 $f2);[v0][v1]hstack=inputs=2" $X264 -an @TMP@
    # parts C and D read an ON-minus-OFF difference video before line 4 decides: |ON - OFF| x8, full size
    fo onoff "$PRIV/$CELL-on-minus-off.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$cp" -i "$cd" -filter_complex "$ONOFF" $X264 -an @TMP@
    # (g) the crops of rule A5: frames 8, 24, 120, rows start picture / OFF / ON, 2x
    for w in "quills:$C_QUILLS" "eyes:$C_EYES" "chest:$C_CHEST"; do
        fo crops "$PRIV/$CELL-crops-${w%%:*}.png" env CANVAS=$SIZE "$CPU" "$PY" -I "$TOOLS/crops1622.py" @TMP@ "${w#*:}" 8,24,120 "start picture=$FIRSTPIC" "OFF=$cd" "ON=$cp"
    done
    log "measured $CELL"
else
    log "no raw export of both arms: no row tool was run"
fi

# (h) the table: one row per measure with OFF, ON, ON minus OFF, the rule's line and the verdict
"$CPU" "$PY" -I - "$R" "$CELL" "$ON" "$OFF" "$TOK" "$PRIV" "$RULE" "$FURROW" "$A9BOX" "$BOXNAME" "$COMMIT" > "$R/tmp/QUAL.txt" 2>> "$R/log/table.err" <<'EOF' && mv "$R/tmp/QUAL.txt" "$TAB" || { log "FAILED table"; fail=1; }
import glob, json, os, re, sys, time
R, CELL, ON, OFF, TOK, PRIV, RULE, FURROW, A9BOX, BOXNAME, COMMIT = sys.argv[1:12]
SECS = 10 if CELL.startswith("fl10") else 15
SIZE = CELL.split("-", 1)[1]
os.environ["TZ"] = "America/Toronto"; time.tzset()
# rule A7: the dense arm-to-arm spreads carried over from 1344x768 (three-seed means); a key that is not here has no
# spread on record and a miss of its line is a MISS
SPREAD = {10: {"text": 0.001, "leaves": 0.004, "pulse": 0.0003, "held": 2.6, "fur8": 0.09, "fur24": 0.01, "fur120": 0.08, "crisp_eyes": 0.011,
               "Y0": 0.1, "Y8": 0.1, "Y24": 0.1, "Y120": 0.1, "psnr_last_vs_last_picture": 0.0, "kept_min": 0.010},
          15: {"text": 0.005, "leaves": 0.001, "pulse": 0.0011, "held": 1.6, "fur8": 0.01, "fur24": 0.05, "fur120": 0.46, "crisp_eyes": 0.001,
               "Y0": 0.1, "Y8": 0.4, "Y24": 0.9, "Y120": 0.6, "psnr_last_vs_last_picture": 0.09, "psnr_first_vs_start_picture": 0.02}}[SECS]

def jload(p):
    try:
        v = json.load(open(p))
        return v[0] if isinstance(v, list) and v else v
    except Exception:
        return None

def jlines(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip().startswith("{")]
    except Exception:
        return []

def text(p):
    try:
        return open(p).read()
    except Exception:
        return ""

def perframe(p, r, key):
    try:
        L = text(p).splitlines()
        fr = [x for x in L if x.strip().startswith("frame")][0].split(":", 1)[1].split()
        de = [x for x in L if x.strip().startswith("detail")][0].split(":", 1)[1].split()
        for f, v in zip(fr, de):
            if v.lower().lstrip("+-") in ("nan", "inf"):
                r[key + "_nan"] = True
            else:
                r[key + f] = float(v)
    except Exception:
        pass

CACHE = {}
def clip(label):
    """the measures of one clip from the tools' own outputs"""
    n = f"{label}-{TOK}"
    if n in CACHE:
        return CACHE[n]
    r = {}
    m = jload(f"{R}/method/{n}-raw.json") or {}
    r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
    pu = jlines(f"{R}/pulse/{n}.jsonl")
    if pu:
        r["pulse"] = (pu[-1].get("still") or {}).get("amp")
        r["pulse_why"] = None if pu[-1].get("still") else "pulse1622: under 2000 still pixels in this clip"
        r["pulse_fur"], r["pulse_sign"] = (pu[-1].get("fur") or {}).get("amp"), (pu[-1].get("sign") or {}).get("amp")
    perframe(f"{R}/pf-fur/{n}-raw.txt", r, "a5fur")
    perframe(f"{R}/pf-fur-a9/{n}-raw.txt", r, "a9fur")
    for f in (8, 24, 120):
        for k2, src in ((f"fur{f}", "a9fur" if FURROW == "a9" else "a5fur"), (f"furb{f}", "a5fur" if FURROW == "a9" else "a9fur")):
            r[k2] = r.get(src + str(f))
            if r.get(src + "_nan"):   # perframe.py's BOX call of rule A9 at 768x1344: exit 0 and nan (tools/SELFCHECK.txt)
                r[k2 + "_why"] = "perframe prints nan: this box starts inside the 16 px margin at this canvas (empty window)"
    h = re.search(r"held (\d+)%", text(f"{R}/cadence/{n}-raw.txt"))
    if h:
        r["held"] = float(h.group(1))
    b = jlines(f"{R}/bgkept/{n}-raw.json")
    if b:
        for key in ("kept_min", "kept_50", "kept_100"):
            r[key] = b[-1].get(key)
    for line in text(f"{R}/dark/{n}-raw.txt").splitlines():
        if "mean Y" in line:
            for f, y in re.findall(r"f(\d+) ([\d.]+)/", line):
                r["Y" + f] = float(y)
    if r.get("Y0") is not None and r.get("Y120") is not None:
        r["Yfall"] = r["Y120"] - r["Y0"]
    s = jload(f"{R}/steps/{n}.json") or {}
    for key in ("psnr_first_vs_start_picture", "psnr_last_vs_last_picture", "pcc_vs_S", "psnr_vs_S_mean"):
        r[key] = s.get(key)
    for row in jlines(f"{R}/crisp/{TOK}.jsonl"):   # crisp: band c 'all' = frames 1..end (as crisprows.py)
        if row.get("label") == ("ON" if label == ON else "OFF"):
            for w in ("eyes", "quill", "head"):
                v = [x for x in row["win"][w]["c"][1:] if x is not None and x == x]
                r["crisp_" + w] = sum(v) / len(v) if v else None
    for line in text(f"{R}/bands/{n}-raw.txt").splitlines():   # chat-run bands.py: finest = hair scale, mid = edge scale
        w = line.split()
        if w and w[0] in ("finest", "mid"):
            for f, v in re.findall(r"f(\d+) ([\d.]+)", line):
                r[("hair" if w[0] == "finest" else "edge") + f] = float(v)
    CACHE[n] = r
    return r

VALID = jload(f"{R}/valid.json") or {}
FP = jload(f"{R}/first/{TOK}.json")
WHY = {"text": "no method1622.py output", "leaves": "no method1622.py output", "pulse": "no pulse1622.py output", "held": "no cadence.py output",
       "kept_min": "no bgkept.py output", "kept_50": "no bgkept.py output", "kept_100": "no bgkept.py output",
       "psnr_first_vs_start_picture": "no steps1622.py output", "psnr_last_vs_last_picture": "no steps1622.py output"}

def val(key):
    if not FP:
        return "pair not measured (no first pass: the log)"
    if not FP.get("noise_equal"):
        return "start noise differs: the pair is not a row"
    a, d = clip(ON), clip(OFF)
    if a.get(key) is None or d.get(key) is None:
        return a.get(key + "_why") or d.get(key + "_why") or WHY.get(key, "no tool output: see FAILED in the log")
    return a[key], d[key]

def over(kind, x, p, d):
    """how far ON (p) is outside the line against OFF (d); 0 or less = the line holds.
    ratio: p <= x * d; le: p <= d; gt: p not lower than d by x or more; ge: p not lower than d by more than x; abs: within x"""
    if kind == "ratio":
        return p - x * d
    if kind == "le":
        return p - d
    df = round(p - d, 6)
    if kind == "gt":
        return (-df - x) if df <= -x else -1.0
    if kind == "ge":
        return -df - x
    return abs(df) - x

def line(name, off, on, diff, thr, verdict, note=None):
    print(f"{name:<44}{off:>14}{on:>14}{diff:>12}  {thr:<44} {verdict}" + (f"   [{note}]" if note else ""))

def emit(name, key, nd, kind=None, x=None, thr="posted, no threshold", get=None):
    """one row: OFF, ON, ON minus OFF; judged on this one seed (rule A4); a miss within the spread of rule A7 is a
    TOLERATED MISS and is told with its numbers"""
    v = get() if get else val(key)
    if isinstance(v, str):
        return line(name, "n/a", "n/a", "n/a", thr, "n/a" if kind else "-", "n/a: " + v)
    p, d = v
    verdict, note = "-", None
    if kind:
        o = over(kind, x, p, d)
        if o <= 1e-9:
            verdict = "HOLD (one seed)"
        else:
            sp = SPREAD.get(key)
            if sp is not None and o <= sp + 1e-9:
                verdict, note = "TOLERATED MISS (one seed)", f"outside the line by {o:.{nd + 1}f}, within the {SECS} s spread {sp} carried over from 1344x768 (rule A7); not a hold"
            else:
                verdict = "MISS (one seed)"
                note = f"outside the line by {o:.{nd + 1}f}; " + (f"the {SECS} s spread carried over from 1344x768 is {sp} (rule A7)" if sp is not None else f"no {SECS} s spread on record for this row (rule A7)")
    line(name, f"{d:.{nd}f}", f"{p:.{nd}f}", f"{p - d:+.{nd}f}", thr, verdict, note)

def pairrow(name, key, nd, extra=None):
    v = (FP or {}).get(key)
    if v is None:
        why = "pair not measured" if not FP else FP.get(key + "_why") or (FP.get("psnr_why") if key == "psnr_mean" else None) or "not in the first-pass record"
        return line(name, "", "n/a", "", "posted, decides nothing (rule A11)", "-", "n/a: " + why)
    line(name, "", f"{v:.{nd}f}" + (extra(FP) if extra else ""), "", "posted, decides nothing (rule A11)", "-")

def background():
    r = (jlines(f"{R}/bg/{TOK}.jsonl") or [None])[-1]
    thr = "ratio_own <= 1.10 (rule A6)"
    if not r or not r.get("valid") or r.get("ratio_own") is None:
        why = "no bgstab.py output" if not r else "bgstab: " + str(r.get("why") or "no textured static background in a mask")
        line("BACKGROUND ratio_own (bgstab)", "", "n/a", "", thr, "n/a", "n/a: " + why)
    else:
        ro = r["ratio_own"]
        line("BACKGROUND ratio_own (bgstab)", "", f"{ro:.3f}", "", thr, "HOLD (one seed)" if ro <= 1.10 + 1e-9 else "MISS (one seed)",
             None if ro <= 1.10 + 1e-9 else f"outside the line by {ro - 1.10:.3f}; no spread on record for this row (rule A7)")
    def sub(key, own):
        def g():
            if not r or not r.get("valid"):
                return "no valid bgstab.py row"
            a = r["arm"].get("own", {}) if own else r["arm"]
            return (a[key], r["dense"][key]) if key in a and key in r["dense"] else "no such figure in the bgstab row"
        return g
    emit("  beside: swim px a frame (own mask)", None, 3, get=sub("swim_mean", True))
    emit("  beside: camera px a frame", None, 2, get=sub("cam_px", True))
    emit("  beside: static_frac", None, 3, get=sub("static_frac", False))

def armline(arm, label):
    v, i = VALID.get(arm) or {}, (FP or {}).get("dense" if arm == "OFF" else "sparse") or {}
    return (f"{arm:3} {label}: job {v.get('job')}, tree {str(v.get('tree'))[:12]}, rung (bucket) {v.get('bucket')}, buckets_seen {v.get('buckets_seen')}, "
            f"forwards {i.get('forwards')}, sol_schedule {i.get('sol_schedule')}, vsa {i.get('vsa_sparsity')}, dynamic_length {i.get('dynamic_length')}, host {v.get('host')}")

wl = [x for x in text(f"{R}/log/qual.log").rsplit(" qual start: ", 1)[-1].splitlines() if " windows " in x]
print(f"QUAL rows, task 1644 (task 1622's measures on another seed), cell {CELL}: HyperFlow Flash first + last, table floor ON against OFF from the same start noise, seed {TOK.rsplit('-s', 1)[1]}, {SIZE}, {TOK}. "
      f"Written {time.strftime('%Y-%m-%d %H:%M %Z')} by tt-project/t1644/qual1644.sh.")
print(armline("ON", ON)); print(armline("OFF", OFF))
print(f"Box {BOXNAME}, build serve commit {COMMIT} (rule A2). Render date of each arm: {PRIV}/<clip>-raw.txt.")
print(f"Rule: {RULE} (A4: lines 1-7 and 9 of part B with OFF in the place of 'served', on seed {TOK.rsplit('-s', 1)[1]} alone; A6: the background rows).")
print(f"Columns: OFF, ON, ON minus OFF, the rule's line, verdict. Every judged row is ONE SEED ({TOK.rsplit('-s', 1)[1]}), where task 1488 judged a three-seed mean (rule A4).")
print("TOLERATED MISS = outside its line by no more than the spread of rule A7 (measured at 1344x768 on three-seed means, carried over, not measured at this canvas); told with its numbers, never a hold.")
print("n/a = not computed, the reason at the end of its row. First-pass rows decide nothing alone (rule A11): their value stands in the ON column (ON against OFF).")
print("Pictures (rule A3): the fitted PNGs ex4-first-z%s.png / ex4-last-z%s.png. %s" % (SIZE, SIZE, ("Windows (rule A5, canvas pixels):" + wl[-1].split(" windows ", 1)[1].split(":", 1)[1]) if wl else ""))
print(f"Line 4's box: the judged rows read {'perframe.py as rule A9 writes it (BOX=' + A9BOX + ' in 1344x768 units)' if FURROW == 'a9' else 'rule A5 fur box in canvas pixels (tools/perframe1622.py, BOXPX)'}; "
      f"the 'beside' rows read {'rule A5 box in canvas pixels (perframe1622.py)' if FURROW == 'a9' else 'perframe.py as rule A9 writes it (BOX=' + A9BOX + ' in 1344x768 units, MARGIN=16)'}. See tools/SELFCHECK.txt.")
print("The crops and difference videos are opened first (rule A9): a number is quoted only after they show the same thing.")
print(f"Tool outputs and log: {R}/ (log/qual.log)\n")
print(f"== {CELL}: {TOK}")
line("row (tool)", "OFF", "ON", "ON - OFF", "line", "verdict")
vo, vn = VALID.get("OFF") or {}, VALID.get("ON") or {}
line("valid: rung (clip json bucket)", str(vo.get("bucket")), str(vn.get("bucket")), "", f"OFF {vo.get('expected')}, ON {vn.get('expected')} (rule A2)",
     "HOLD" if VALID.get("valid") else "NOT VALID")
ns = lambda v: str(((v.get("noise_sha256") or {}).get("video") if isinstance(v.get("noise_sha256"), dict) else v.get("noise_sha256")) or "n/a")[:12]
line("valid: start noise sha256 (video, 12)", ns(vo), ns(vn), "", "equal, else the pair is no row", "HOLD" if VALID.get("noise_equal") else "NOT VALID")
pairrow("first pass: luma PSNR dB (min)", "psnr_mean", 2, lambda fp: f" ({fp.get('psnr_min'):.1f})")
pairrow("first pass: PCC denoised latent", "pcc_latent", 4)
emit("first pass: PCC frames (steps1622)", "pcc_vs_S", 4, thr="posted (ON against OFF; OFF against itself)")
pairrow("first pass: audio cosine", "audio_cos", 4)
emit("1 FLICKER static_text (method)", "text", 3, "ratio", 1.03, thr="ON <= 1.03 x OFF")
emit("1 FLICKER static_leaves (method)", "leaves", 3, "ratio", 1.03, thr="ON <= 1.03 x OFF")
emit("2 PULSE still amp (pulse)", "pulse", 4, "le", None, thr="ON not higher than OFF")
emit("2 beside: pulse amp, fur window", "pulse_fur", 4)
emit("2 beside: pulse amp, sign window", "pulse_sign", 4)
emit("3 HELD FRAMES % (cadence)", "held", 1, "le", None, thr="ON not higher than OFF")
for f in (8, 24, 120):
    emit(f"4 FUR DETAIL frame {f} (perframe)", f"fur{f}", 2, "gt", 0.10, thr="ON not lower than OFF by 0.10 or more")
for f in (8, 24, 120):
    emit(f"4 beside: fur detail f{f}, the other box", f"furb{f}", 2, thr="posted (see 'Line 4's box' above)")
for nm, lab in (("hair", "hair scale (bands finest)"), ("edge", "edge scale (bands mid)")):
    for f in (8, 24, 120):
        emit(f"4 beside: {lab} f{f}", f"{nm}{f}", 2, thr="posted: whole frame, 1.00 = start picture")
emit("5 THIN LINES eyes (crisp c, all)", "crisp_eyes", 3, "gt", 0.10, thr="ON not lower than OFF by 0.10 or more")
emit("5 beside: quill (crisp c, all)", "crisp_quill", 3)
emit("5 beside: head (crisp c, all)", "crisp_head", 3)
for f in (0, 8, 24, 120):
    emit(f"6 LUMA mean Y frame {f} (dark)", f"Y{f}", 1, "abs", 1.0, thr="ON within 1.0 grey level of OFF")
emit("6 beside: mean Y frame 120 minus frame 0", "Yfall", 1, thr="posted for both arms (rule A8: darkening)")
emit("7 LAST FRAME vs last picture dB", "psnr_last_vs_last_picture", 2, "ge", 1.0, thr="ON not over 1.0 dB under OFF")
emit("7 frame 0 vs start picture dB", "psnr_first_vs_start_picture", 2, "ge", 1.0, thr="ON not over 1.0 dB under OFF")
emit("BACKGROUND kept_min (bgkept)", "kept_min", 3, "ge", 0.02, thr="ON not lower than OFF by over 0.02 (A6)")
emit("BACKGROUND kept_50 (bgkept)", "kept_50", 3, "ge", 0.01, thr="ON at most 0.01 lower than OFF (A6)")
emit("BACKGROUND kept_100 (bgkept)", "kept_100", 3, "ge", 0.01, thr="ON at most 0.01 lower than OFF (A6)")
background()
print("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the clips, difference videos and crops named at the end; no number]")
print("\nNot in this table: VBench (rule A10, fasth3-score only), the audio listen row, the timing line. A cell that swims in the difference video does not hold (rule A6), whatever the rows say.")
run = text(f"{R}/log/qual.log").rsplit(" qual start: ", 1)[-1].splitlines()[1:]   # this run's lines only
fails = [x.strip() for x in run if " FAILED " in x or " STOP" in x]
if fails:
    print("failed in the log of this run (last 12):\n  " + "\n  ".join(fails[-12:]))
print("\nFor looking (raw export = x264 veryfast crf 17 mbtree=0 from the lossless frames, no filter; difference video = frame minus the frame before, absolute, x8, directly under the colour video; "
      "off-on = OFF left, ON right; on-minus-off = |ON - OFF| x8; crop sheets 2x, frames 8 / 24 / 120, rows start picture / OFF / ON):")
names = [f"{OFF}-{TOK}-raw.mp4", f"{OFF}-{TOK}-raw-over-diff.mp4", f"{OFF}-{TOK}-raw.txt", f"{ON}-{TOK}-raw.mp4", f"{ON}-{TOK}-raw-over-diff.mp4", f"{ON}-{TOK}-raw.txt",
         f"{CELL}-off-on.mp4", f"{CELL}-on-minus-off.mp4", f"{CELL}-crops-quills.png", f"{CELL}-crops-eyes.png", f"{CELL}-crops-chest.png"]
for nm in names:
    print(f"{PRIV}/{nm}" + ("" if os.path.exists(f"{PRIV}/{nm}") else "   [NOT WRITTEN: the log]"))
for pth in sorted(glob.glob(f"{R}/bgviz/{TOK}.*.jpg")):
    print(pth)
EOF
[ -s "$TAB" ] && log "table: $TAB"
log "qual done: $CELL, fail=$fail"
exit $fail
