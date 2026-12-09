#!/bin/bash
# CPU only: the picture rows of this task's rule file (/home/smarton/fasth3/private/flash/RULE-add-1633.txt) for an arm
# against the base arm B of its own job, same start noise, 243 frames, seeds 44 42 43, one cell of the rule a run:
#   fl10  T1633_CASE=ex4s-n243-f6-e (the default): 10 s first + last picture, hedgehog ex4. Lines 1-7 of RULE.txt, the
#         background line, the known defects (sway, luma against the start picture).
#   tx10  T1633_CASE=mos-n243-f6-t: 10 s text only, scene mo. No start picture, so only the rule's tx10 lines:
#         still-area flicker (flicker1633.py beside this file: the measure of t1538/flicker_own.py, each clip on its
#         own still area) at most 1.03 x B, pulse and held frames not higher than B, frame mean luma within 1.0 grey of
#         B at frames 0, 8, 24, 120 (dark.py's mean Y; its fits against a picture are not read), the background line.
#         The pulse is read on the whole frame (pulse1633.py beside this file: pulse1432.py's measure without its
#         still mask), as scene mo has no pixel that stays put: pulse1432.py's still amp is n/a there, posted beside.
# Both cells: the first pass (luma PSNR, latent PCC, audio cosine: posted), every line read per seed, and for looking
# look/<k>-page.mp4 = the pair (base left, arm right, labelled, 1280 px wide) over the two difference videos.
#   [T1633_CASE=<case>] qual1633.sh <ARM label> <BASE label>     e.g. T1633_CASE=mos-n243-f6-t qual1633.sh fl1633a fl1633a0
# A label is the folder, the clip prefix and the name in the table; its forwards are the case's. The longer spec of
# qual1620.sh still works: <name>=<label>[/<clip prefix>]:<f>.
# A copy of qual1620.sh (the tx10 cell, the labels as arguments and T1633_CASE are new here), itself a copy of
# qual1616.sh changed in:
#   - the root (/home/smarton/fasth3/data/t1633, T1633_ROOT) and the arm spec: a clip prefix beside the label;
#   - the labels drawn on the clips (fl1633a, fl1633e = balanced pins; fl1633a0, fl1633e0 = base);
#   - the verdicts follow the rule file: every line is read per seed (HOLD/MISS for 44, 42, 43 against B's value of
#     that seed) and a line missed on 2 or 3 seeds ends the arm, where qual1616.sh judged lines 1-4, 6, 7 on the
#     three-seed mean and line 5 and the known defects on every seed. The thresholds themselves are the same;
#   - the background line is the three-seed mean of ratio_own <= 1.100 alone ('*' = a seed over 1.100; the seed-spread
#     mark and the static_frac verdict of qual1616.sh are gone, static_frac is posted);
#   - known defects (sway, luma f8/f24/f120): a seed is worse per the rule, worse on 2 of 3 seeds = MISS;
#   - arm o only: a seed whose latent_sha256 differs from B's is not a row (the rule's O arm); the records' latent
#     sha256 and decode / fidelity settings are read in the first pass;
#   - a LINES block (per seed and verdict per rule line) and the ARM verdict replace the PER SEED block;
#   - look/<k>-absdiff.mp4: |arm - base| x8 of the two raw exports, beside the pair.
# An arm is the clips <root>/out/<label>/<prefix>-<case>-s<seed>.{json,rows.npy,mp4} and
# <root>/out/<label>/frames/<prefix>-<case>-s<seed>.{yuv,audio.npy}, <case> being the scene, frame count and last
# letter of T1633_CASE with the arm's <f>; the prefix is the label when not given;
# <root> = /home/smarton/fasth3/data/t1633 (T1633_ROOT replaces it). The script links them under <root>/view/<name>/
# with one case name (fx) for both arms and writes only <root>/view, <root>/post/<ARM>-vs-<BASE>/ and the table
# <root>/post/QUAL-<ARM>-vs-<BASE>.txt.
# In the code SP is the ARM and DN the BASE (names kept from qual1488.sh). One fasth3-cpu process at a time. A rerun
# skips every output that is there; a failed tool logs "FAILED <what>" and the script goes on (exit 1 at the end).
# Warm clips (w*) are never read. No VBench here: fasth3-score.
# T1633_CANVAS=c1536x672 (fl10 only): the clips of a plan token with that canvas suffix, <prefix>-<case>-s<seed>-c1536x672.
# The tools then run through canvas1633.py beside this file (frame size and boxes follow the canvas: its header has the
# reading of every line), the pictures are the ones the clips were given (<clip>.start.png, .last.png of the base arm's
# folder, else fitted here from the 1344x768 ones), and every output carries the suffix: <root>/view-<canvas>/,
# <root>/post/<ARM>-vs-<BASE>-<canvas>/, QUAL-<ARM>-vs-<BASE>-<canvas>.txt. Unset: nothing changes.
# Launch: T1633_CASE=mos-n243-f6-t ttp detach --cores 4 qual1633a -- bash tt-project/t1633/qual1633.sh fl1633a fl1633a0
set -u
[ $# -ge 2 ] || { echo "usage: [T1633_CASE=ex4s-n243-f6-e|mos-n243-f6-t] qual1633.sh <ARM label> <BASE label>   (or <name>=<label>[/<clip prefix>]:<f4|f6|f8> for each)"; exit 2; }
CASE=${T1633_CASE:-ex4s-n243-f6-e}
[[ $CASE =~ ^(ex4s-(n243|n124|n362)-(f[468])-e|mos-(n243|n124|n362)-(f[468])-t)$ ]] || { echo "T1633_CASE: ex4s-n243-f6-e (fl10) or mos-n243-f6-t (tx10), not $CASE"; exit 2; }
SCN=${CASE%%-*}; KIND=${CASE##*-}; N=${BASH_REMATCH[2]}${BASH_REMATCH[4]}; CF=${BASH_REMATCH[3]}${BASH_REMATCH[5]}
CANVAS=${T1633_CANVAS:-}; CS=${CANVAS:+-$CANVAS}
[ -z "$CANVAS" ] || { [[ $CANVAS =~ ^c[1-9][0-9]*x[1-9][0-9]*$ ]] && [ "$KIND" = e ]; } || { echo "T1633_CANVAS: c<width>x<height> (the fl10 cell only), not $CANVAS"; exit 2; }
H=$(cd "$(dirname "$0")" && pwd)
spec() { case $1 in *=*) echo "$1" ;; *) echo "$1=$1:$CF" ;; esac; }     # a label alone: its own name and prefix, the case's forwards
arm() { [[ $1 =~ ^[a-z][a-z0-9]*=[a-z0-9-]+(/[a-z0-9-]+)?:f[468]$ ]] || { echo "arm: <label> (letters and digits) or <name>=<label>[/<clip prefix>]:<f4|f6|f8>, not $1"; exit 2; }; }
A1=$(spec "$1"); A2=$(spec "$2")
arm "$A1"; arm "$A2"
SP=${A1%%=*}; DN=${A2%%=*}; SPL=${A1#*=}; DNL=${A2#*=}
[ "$SP" != "$DN" ] || { echo "arm and base have one name: $SP"; exit 2; }
fw() { local lf; [ "$1" = "$SP" ] && lf=$SPL || lf=$DNL; echo "${lf##*:f}"; }     # forwards of an arm name
txtof() {   # the label drawn on an arm's clip
    case $1 in fl1633a|fl1633e) echo "balanced pins" ;; fl1633b|fl1633f) echo "balanced blocks fp32 on" ;; fl1633[aebf]0) echo "base" ;; *) echo "$1" ;; esac
}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                # the start picture the chat-run scripts were run with
SC=/home/smarton/fasth3/private/sharp-chili
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py                  # task 1432's file (same sha256 as its branch); its worktree is gone
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png, ex4-last.png: the pictures the jobs were given
ROOT=${T1633_ROOT:-/home/smarton/fasth3/data/t1633}
OUT=$ROOT/view$CS
R=$ROOT/post/$SP-vs-$DN$CS
TAB=$ROOT/post/QUAL-$SP-vs-$DN$CS.txt
F=fx
ONLY=${QUAL_ONLY:-}
BOX=100,330,320,240
P1=$FR/ex4-first.png; P2=$FR/ex4-last.png; RUN=("$PY" -I)   # the two pictures and the way a tool is run: T1633_CANVAS replaces them below
SHEETS="quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X8='lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
DIFF="format=gbrp,tblend=all_mode=difference,$X8"
ABSD="[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,$X8"   # |arm - base| x8, same frame of both
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
case $N in n124) TF=8,24,60,120 ;; n243) TF=8,24,60,120,180,235 ;; *) TF=8,24,60,120,180,235,300,355 ;; esac
# the view: each arm's clips as <arm name>/<arm name>-<case with fx for <f>>-s<seed> (links), so both arms share the case name
for a in "$SP=$SPL" "$DN=$DNL"; do
    nm=${a%%=*}; lf=${a#*=}; lp=${lf%%:*}; lb=${lp%%/*}; px=${lp#*/}; f=${lf##*:}; mkdir -p "$OUT/$nm/frames"   # px = lb without a /
    for s in 44 42 43; do
        b=$px-$SCN-$N-$f-$KIND-s$s$CS; dst=$nm-$SCN-$N-$F-$KIND-s$s
        for e in json rows.npy mp4; do [ -e "$ROOT/out/$lb/$b.$e" ] && ln -sfn "$ROOT/out/$lb/$b.$e" "$OUT/$nm/$dst.$e"; done
        for e in yuv audio.npy; do [ -e "$ROOT/out/$lb/frames/$b.$e" ] && ln -sfn "$ROOT/out/$lb/frames/$b.$e" "$OUT/$nm/frames/$dst.$e"; done
    done
done
[ -d "$OUT/$SP" ] && [ -d "$OUT/$DN" ] || { echo "no $OUT/$SP or no $OUT/$DN"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,fr,first,steps,method,cadence,pf-fur,bands,dark,flicker,pulse,pulsew,crisp,bg,bgviz,sway,look,log,tmp/exp} "$(dirname "$TAB")" || exit 3
fail=0
qual_log() { echo "$(TZ=America/Toronto date '+%F %T') $*" | tee -a "$R/log/qual.log"; }
if [ -n "$CANVAS" ]; then   # the tools through canvas1633.py, the pictures as the clips were given them
    CV=("$PY" -I "$H/canvas1633.py" "$CANVAS"); RUN=("${CV[@]}" run); mkdir -p "$R/pic" || exit 3
    "${CV[@]}" boxes > "$R/tmp/canvas.json" && mv "$R/tmp/canvas.json" "$R/canvas.json" || { echo "canvas1633.py: no boxes for $CANVAS"; exit 2; }
    SHEETS=$("${CV[@]}" sheets)
    lp=${DNL%%:*}; lb=${lp%%/*}; px=${lp#*/}
    for w in start:first last:last; do
        o=$R/pic/${w%%:*}.png; [ -s "$o" ] && continue
        src=$(ls "$ROOT/out/$lb/$px-$SCN-$N-"*"-$KIND-s"[0-9]*"$CS.${w%%:*}.png" 2> /dev/null | head -n 1)
        if [ -n "$src" ]; then cp "$src" "$o" && qual_log "picture ${w%%:*}: the driver's $src"
        else "${CV[@]}" fit "$FR/ex4-${w#*:}.png" "$o" && qual_log "picture ${w%%:*}: fitted here from $FR/ex4-${w#*:}.png (none of the driver's in $ROOT/out/$lb)"; fi
    done
    P1=$R/pic/start.png; P2=$R/pic/last.png; PIC=$P1
    [ -s "$P1" ] && [ -s "$P2" ] || { echo "no pictures for $CANVAS in $R/pic"; exit 3; }
fi

# so <kind> <out> <command...>: the command's stdout is the output.
# fo <kind> <out> <command...>: the command writes the file itself, at the argument that holds @TMP@.
# Both: skipped when <out> is there; written under tmp/ and moved; a failure logs FAILED and returns 1.
so() {
    local k=$1 o=$2 t=$SECONDS tmp; shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o")
    "$@" > "$tmp" 2>> "$R/log/$k.err" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { qual_log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; qual_log "FAILED $k $(basename "$o")"; fail=1; return 1
}
fo() {
    local k=$1 o=$2 t=$SECONDS tmp a; local -a cmd=(); shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o"); rm -f "$tmp"
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    "${cmd[@]}" >> "$R/log/$k.log" 2>&1 </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { qual_log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; qual_log "FAILED $k $(basename "$o")"; fail=1; return 1
}
raw() {  # raw <clip name>: the one export line of every clip (measure1345.py export --arms raw) -> clips/<name>-raw.mp4
    local n=$1 t=$SECONDS
    [ -s "$R/clips/$n-raw.mp4" ] && return 0
    "$CPU" "${RUN[@]}" "$M5" export "$R/fr/$n.yuv" "$P1" "$R/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$R/tmp/exp/$n-raw.mp4" ] && mv "$R/tmp/exp/$n-raw.mp4" "$R/clips/$n-raw.mp4" && { qual_log "ok export $n $((SECONDS - t))s"; return 0; }
    rm -f "$R/tmp/exp/$n-raw.mp4"; qual_log "FAILED export $n"; fail=1; return 1
}

# first pass of one pair (the only measure this script takes itself): noise and latent sha256 of the two records, luma
# PSNR of the lossless frames, PCC of the denoised latent (.rows.npy), cosine of the sound (.audio.npy)
read -r -d '' FIRST <<'EOF'
import json, os, sys
import numpy as np
dn, sp = sys.argv[1:3]          # <out>/<label>/<label>-<case> of the dense and of the sparse clip
def rec(p):
    v = json.load(open(p + ".json"))
    return v[0] if isinstance(v, list) else v
def fr(p, ext):
    return os.path.join(os.path.dirname(p), "frames", os.path.basename(p) + ext)
rd, rp = rec(dn), rec(sp)
nd, ns = rd.get("noise_sha256"), rp.get("noise_sha256")
out = {"noise_dense": nd, "noise_sparse": ns, "noise_equal": bool(nd) and nd == ns and all(nd.values()) if isinstance(nd, dict) else bool(nd) and nd == ns}
ld, ls = rd.get("latent_sha256"), rp.get("latent_sha256")
out.update(latent_dense=ld, latent_sparse=ls, latent_equal=(ld == ls) if ld and ls else None)
for k, r in (("dense", rd), ("sparse", rp)):
    out[k] = {x: r.get(x) for x in ("job", "tree", "sol_schedule", "vsa_sparsity", "dynamic_length", "forwards", "call_s", "noise_error",
                                    "overlap_env", "decode_tile_overlap", "qkv_env", "ff_up_env", "agmm_mode_env")}
sh = rd.get("frames_shape") or [0, 1152, 1344]
W, H = int(sh[2]), int(sh[1]) * 2 // 3
fs = W * H * 3 // 2
a, b = np.memmap(fr(dn, ".yuv"), np.uint8, "r"), np.memmap(fr(sp, ".yuv"), np.uint8, "r")
if a.size == b.size and a.size and a.size % fs == 0:
    per = []
    for i in range(a.size // fs):
        d = a[i * fs:i * fs + W * H].astype(np.float32) - b[i * fs:i * fs + W * H].astype(np.float32)
        mse = float(np.mean(d * d, dtype=np.float64))
        per.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
    out.update(frames=len(per), psnr_mean=round(float(np.mean(per)), 2), psnr_min=round(float(np.min(per)), 2), psnr_min_at=int(np.argmin(per)))
else:
    out["psnr_why"] = f"frame files differ in size or are not whole {W}x{H} frames ({a.size} and {b.size} bytes)"
for key, ext, f in (("pcc_latent", ".rows.npy", lambda p, e: p + e), ("audio_cos", ".audio.npy", fr)):
    try:
        x, y = (np.load(f(p, ext)).astype(np.float64).ravel() for p in (dn, sp))
        if x.size != y.size:
            out[key + "_why"] = f"sizes differ ({x.size} and {y.size})"
        elif key == "pcc_latent":
            out[key] = round(float(np.corrcoef(x, y)[0, 1]), 5)
        else:
            out[key] = round(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)), 5)
    except Exception as e:
        out[key + "_why"] = f"{type(e).__name__}: {e}"[:120]
print(json.dumps(out))
EOF

qual_log "qual start: sparse $SP against dense $DN, $SCN $N $F $KIND${ONLY:+, only $ONLY}"
for req in $SCN-$N-$F-$KIND; do
for s in 44 42 43; do
    k=$req-s$s; d=$DN-$k; p=$SP-$k
    # shellcheck disable=SC2254
    [ -z "$ONLY" ] || case $k in $ONLY) ;; *) continue ;; esac
    miss=
    for x in "$DN/$d.json" "$DN/frames/$d.yuv" "$SP/$p.json" "$SP/frames/$p.yuv"; do [ -s "$OUT/$x" ] || miss="$miss $x"; done
    [ -z "$miss" ] || { qual_log "skip $k: missing$miss"; continue; }
    # frames and sound under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
    for a in "$DN" "$SP"; do ln -sf "$OUT/$a/frames/$a-$k.yuv" "$R/fr/$a-$k.yuv"; ln -sf "$OUT/$a/frames/$a-$k.audio.npy" "$R/fr/$a-$k.aud.npy"; done
    so first "$R/first/$k.json" "$CPU" "$PY" -I -c "$FIRST" "$OUT/$DN/$d" "$OUT/$SP/$p"
    # frame steps (line 8's hitch), frame 0 and the last frame against the pictures (line 7); D against itself, sparse against D
    first=$P1; last=-
    case $req in *-t) first=- ;; *-e) last=$P2 ;; esac
    fo steps "$R/steps/$d.json" "$CPU" "${RUN[@]}" "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" "$first" "$last"
    fo steps "$R/steps/$p.json" "$CPU" "${RUN[@]}" "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" "$first" "$last"
    raw "$d" && raw "$p" || continue
    cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
    for n in "$d" "$p"; do
        c=$R/clips/$n-raw.mp4
        echo "$n|HyperFlow Flash ${n%%-*}|$(fw "${n%%-*}")|$c" > "$R/tmp/pulse.$n.list"
        fo pulse "$R/pulse/$n.jsonl" "$CPU" "${RUN[@]}" "$PULSE" read @TMP@ "$R/tmp/pulse.$n.list"
        case $req in
            ex4s-*)
                fo method "$R/method/$n-raw.json" "$CPU" "${RUN[@]}" "$CHAT/method.py" "$PIC" @TMP@ "$c"
                so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
                so pf-fur "$R/pf-fur/$n-raw.txt" env BOX=$BOX MARGIN=16 "$CPU" "${RUN[@]}" "$CHAT/perframe.py" "$PIC" "$c"
                so bands "$R/bands/$n-raw.txt" env MARGIN=16 "$CPU" "$PY" -I "$CHAT/bands.py" "$PIC" "$c"
                so dark "$R/dark/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
                so sway "$R/sway/$n-raw.txt" "$CPU" "${RUN[@]}" "$T/t1577/sway.py" "$c" ;;
            mos-*)   # tx10: the pulse on the whole frame, held frames, the frame mean luma (dark.py's mean Y line; the picture it is given is not read)
                fo pulsew "$R/pulsew/$n.json" "$CPU" "$PY" -I "$H/pulse1633.py" "$(dirname "$PULSE")" @TMP@ "$c"
                so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
                so dark "$R/dark/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" ;;
        esac
    done
    case $req in
        ex4s-*) echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
            fo bg "$R/bg/$k.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
            fo crisp "$R/crisp/$k.jsonl" "$CPU" "${RUN[@]}" "$SC/crisp.py" "$PIC" @TMP@ "D=$cd" "P=$cp" ;;
        *)  echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
            fo bg "$R/bg/$k.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
            # tx10's flicker line: each clip on its own still area (the measure of t1538/flicker_own.py), base first
            fo flicker "$R/flicker/$k.json" "$CPU" "$PY" -I "$H/flicker1633.py" "$T/t1538" @TMP@ "$cd" "$cp" ;;
    esac
    if true; then   # for looking: dense left, sparse right; the difference videos; |sparse - dense| x8; the page; the crops
        for n in "$d" "$p"; do
            fo diff "$R/look/$n-diff.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$R/clips/$n-raw.mp4" -vf "$DIFF" $X264 -an @TMP@
        done
        txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
        fo sbs "$R/look/$k-pair.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$cd" -i "$cp" -filter_complex \
            "[0:v]drawtext=text='$(txtof "$DN")':$txt[a];[1:v]drawtext=text='$(txtof "$SP")':$txt[b];[a][b]hstack=inputs=2,scale=1280:-2" $X264 -an @TMP@
        fo absdiff "$R/look/$k-absdiff.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$cp" -i "$cd" -filter_complex "$ABSD" $X264 -an @TMP@
        [ -s "$R/look/$d-diff.mp4" ] && [ -s "$R/look/$p-diff.mp4" ] && [ -s "$R/look/$k-pair.mp4" ] && \
            fo page "$R/look/$k-page.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$R/look/$k-pair.mp4" -i "$R/look/$d-diff.mp4" \
                -i "$R/look/$p-diff.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2,scale=1280:-2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
        case $req in
            ex4s-*) for w in $SHEETS; do
                    fo crops "$R/look/$k-${w%%:*}.png" "$CPU" "${RUN[@]}" "$SC/crops.py" @TMP@ "${w#*:}" 8,24,120 "start picture=$P1" "$(txtof "$DN")=$cd" "$(txtof "$SP")=$cp"
                done ;;
            *)  for w in centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160; do
                    fo crops "$R/look/$k-${w%%:*}.png" "$CPU" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" "$TF" "$(txtof "$DN")=$cd" "$(txtof "$SP")=$cp"
                done ;;
        esac
    fi
    qual_log "measured $k"
done
done

# the rows table: one row per rule line and request; cells are sparse/dense
QSPL=$SPL QDNL=$DNL "$CPU" "$PY" -I - "$R" "$SP" "$DN" "$N" "$F" "$SCN-$N-$F-$KIND" > "$R/tmp/QUAL.txt" 2>> "$R/log/table.err" <<'EOF' && mv "$R/tmp/QUAL.txt" "$TAB" || { qual_log "FAILED table"; fail=1; }
import glob, json, os, re, sys, time
R, SP, DN, N, F, REQ = sys.argv[1:7]
TEXT = REQ.startswith("mos")   # the tx10 cell: text only, no start picture
SEEDS = ("44", "42", "43")
os.environ["TZ"] = "America/Toronto"; time.tzset()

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

CV = jload(f"{R}/canvas.json")   # T1633_CANVAS: canvas1633.py's boxes (None: the 1344x768 clips, nothing changes)
CACHE = {}
MISSED = {}   # seed -> the rows it misses
LINES = {}    # rule line -> seed -> the HOLD / MISS / n/a of each of its rows
BG = {}       # the background line: seed -> ok / over / n/a, and its verdict
def clip(label, k):
    """the measures of one clip from the tools' own outputs"""
    n = f"{label}-{k}"
    if n in CACHE:
        return CACHE[n]
    r = {}
    m = jload(f"{R}/method/{n}-raw.json") or {}
    r["text"], r["leaves"], r["still"] = m.get("static_text"), m.get("static_leaves"), m.get("static_still")
    pu = jlines(f"{R}/pulse/{n}.jsonl")
    if pu:
        r["pulse"] = (pu[-1].get("still") or {}).get("amp")
        r["pulse_why"] = None if pu[-1].get("still") else "pulse1432: under 2000 still pixels in this clip"
    try:
        L = text(f"{R}/pf-fur/{n}-raw.txt").splitlines()
        fr = [x for x in L if x.strip().startswith("frame")][0].split(":", 1)[1].split()
        de = [x for x in L if x.strip().startswith("detail")][0].split(":", 1)[1].split()
        for f, v in zip(fr, de):
            r["fur" + f] = float(v)
    except Exception:
        pass
    h = re.search(r"held (\d+)%", text(f"{R}/cadence/{n}-raw.txt"))
    if h:
        r["held"] = float(h.group(1))
    sw = re.search(r"max shift (\d+) px", text(f"{R}/sway/{n}-raw.txt"))
    if sw:
        r["sway"] = float(sw.group(1))
    r["pulse_whole"] = ((jload(f"{R}/pulsew/{n}.json") or {}).get("whole") or {}).get("amp")   # pulse1633.py
    fl = (jload(f"{R}/flicker/{k}.json") or {}).get("arm" if label == SP else "base") or {}   # flicker1633.py: one file a pair
    r["flick_own"], r["flick_on_base"] = fl.get("on_own_mask"), fl.get("on_base_mask")
    for line in text(f"{R}/dark/{n}-raw.txt").splitlines():
        if "mean Y" in line:
            for f, y in re.findall(r"f(\d+) ([\d.]+)/", line):
                r["Y" + f] = float(y)
    s = jload(f"{R}/steps/{n}.json") or {}
    for key in ("max_over_median", "psnr_first_vs_start_picture", "psnr_last_vs_last_picture", "pcc_vs_S", "psnr_vs_S_mean"):
        r[key] = s.get(key)
    for row in jlines(f"{R}/crisp/{k}.jsonl"):   # crisp.py: band c 'all' = frames 1..end (as crisprows.py)
        if row.get("label") == ("P" if label == SP else "D"):
            for w in ("eyes", "quill", "head") if not CV else [x for x in ("eyes", "quill", "head", "frame") if x in row["win"]]:
                v = [x for x in row["win"][w]["c"][1:] if x == x]
                r["crisp_" + w] = sum(v) / len(v) if v else None
    for line in text(f"{R}/bands/{n}-raw.txt").splitlines():   # chat-run bands.py: finest = hair scale, mid = edge scale
        w = line.split()
        if w and w[0] in ("finest", "mid"):
            for f, v in re.findall(r"f(\d+) ([\d.]+)", line):
                r[("hair" if w[0] == "finest" else "edge") + f] = float(v)
    CACHE[n] = r
    return r

FIRSTP = {os.path.basename(p)[:-5]: jload(p) for p in glob.glob(f"{R}/first/*.json")}
WHY = {"text": "no method.py output", "leaves": "no method.py output", "still": "no method.py output", "pulse": "no pulse1432.py output", "held": "no cadence.py output",
       "flick_own": "no flicker1633.py output", "flick_on_base": "no flicker1633.py output", "pulse_whole": "no pulse1633.py output",
       "max_over_median": "no steps1429.py output", "psnr_first_vs_start_picture": "no start picture in this request",
       "psnr_last_vs_last_picture": "no last picture in this request"}

def notrow(fp):
    """why a seed's pair has no values in the table (None: it has)"""
    if not fp:
        return "pair not measured"
    if not fp.get("noise_equal"):
        return "start noise differs: the pair is not a row"
    return None

def aside(fp):
    """arm o is the decode's overlap alone, so its latent is the base's: a seed where it is not is no row for o. Its
    values stay in the table in ( ) and are not counted"""
    if SP == "o" and not fp.get("latent_equal"):
        return "latent_sha256 differs from the base's or is in no record: not a row for arm o, its values in ( ) are not counted"
    return None

def val(req, key):
    def g(s):
        k = f"{req}-s{s}"
        fp = FIRSTP.get(k)
        if notrow(fp):
            return notrow(fp)
        a, d = clip(SP, k), clip(DN, k)
        if a.get(key) is None or d.get(key) is None:
            return a.get(key + "_why") or d.get(key + "_why") or WHY.get(key, "no tool output: see FAILED in the log")
        return (a[key], d[key], aside(fp)) if aside(fp) else (a[key], d[key])
    return g

def ok(kind, x, p, d):
    """le_x: p <= d + x; ratio: p <= x * d; le: p <= d; gt / ge: p not lower than d by x or more / by more than x;
    abs: within x"""
    if kind == "le_x":
        return p <= d + x + 1e-9
    if kind == "ratio":
        return p <= x * d + 1e-9
    if kind == "le":
        return p <= d + 1e-9
    df = round(p - d, 6)
    return df > -x if kind == "gt" else df >= -x if kind == "ge" else abs(df) <= x

def line(name, cells, mean, thr, verdict, why=None):
    print(f"{name:<42}" + "".join(f"{c:>17}" for c in cells) + f"{mean:>17}  {thr:<40} {verdict}" + (f"   [n/a: {why}]" if why else ""))

def verdict(st):
    """st: the HOLD / MISS / n/a of seeds 44, 42, 43. RULE-add-1633: missed on 2 or 3 seeds = MISS. OPEN = the seeds
    not measured could still make it 2"""
    n, bad = sum(w != "n/a" for w in st), sum(w == "MISS" for w in st)
    if not n:
        return "n/a"
    return ("MISS" if bad >= 2 else "OPEN" if bad + 3 - n >= 2 else "HOLD") + (f" ({n} of 3 seeds)" if n < 3 else "")

def word(g, w):
    return {"HOLD": "ok", "MISS": "worse"}.get(w, w) if g.startswith("KD") else w   # a known defect is 'worse' on a seed

def emit(name, get, nd, kind=None, x=None, thr="posted, no threshold", g=None):
    """a row of arm/base cells, read per seed: a seed misses (*) when its own value breaks the threshold against the
    base's value of that seed; the row is a MISS when 2 or 3 seeds miss. g = the rule line the row is part of"""
    g = g or name.strip()
    cells, ps, ds, st, why = [], [], [], [], None
    for s in SEEDS:
        v = get(s)
        if isinstance(v, str):
            cells.append("n/a"); st.append("n/a"); why = why or f"s{s}: {v}"
        elif len(v) == 3:   # a seed that is no row (aside): its values in ( ), not counted
            cells.append(f"({v[0]:.{nd}f}/{v[1]:.{nd}f})"); st.append("n/a"); why = why or f"s{s}: {v[2]}"
        else:
            p, d = v
            miss = bool(kind) and not ok(kind, x, p, d)
            ps.append(p); ds.append(d); st.append("MISS" if miss else "HOLD")
            if miss:
                MISSED.setdefault(s, []).append(name.strip())
            cells.append(f"{p:.{nd}f}/{d:.{nd}f}" + ("*" if miss else ""))
        if kind:
            LINES.setdefault(g, {}).setdefault(s, []).append(st[-1])
    mean = f"{sum(ps) / len(ps):.{nd}f}/{sum(ds) / len(ds):.{nd}f}" if ps else "n/a"
    line(name, cells, mean, thr, f"{verdict(st):<21}" + "  ".join(f"{s} {word(g, w)}" for s, w in zip(SEEDS, st)) if kind else "-", why)

def firstpass(req):
    def one(name, key, nd, extra=None):
        cells, vals, why = [], [], None
        for s in SEEDS:
            fp = FIRSTP.get(f"{req}-s{s}")
            v = (fp or {}).get(key)
            if v is None:
                cells.append("n/a"); why = why or f"s{s}: " + ("pair not measured" if not fp else fp.get(key + "_why") or (fp.get("psnr_why") if key == "psnr_mean" else None) or "not in the first-pass record")
            else:
                vals.append(v); cells.append(f"{v:.{nd}f}" + (extra(fp) if extra else ""))
        line(name, cells, f"{sum(vals) / len(vals):.{nd}f}" if vals else "n/a", "posted, decides nothing", "-", why)
    def same(name, key, thr, judged=True):
        eq = [(FIRSTP.get(f"{req}-s{s}") or {}).get(key) for s in SEEDS]
        line(name, ["n/a" if e is None else "equal" if e else "DIFFERS" for e in eq], "", thr, "-" if not judged else
             "n/a" if all(e is None for e in eq) else "MISS" if any(e is False for e in eq) else "HOLD" + ("" if all(eq) else f" ({sum(1 for e in eq if e)} of 3 seeds)"))
    same("first pass: start noise sha256", "noise_equal", "equal, else the pair is no row")
    same("first pass: latent sha256 (records)", "latent_equal", "arm o: equal, else the seed is no row" if SP == "o" else "posted, decides nothing", SP == "o")
    one("first pass: luma PSNR dB (min)", "psnr_mean", 2, lambda fp: f" ({fp.get('psnr_min'):.1f})")
    one("first pass: PCC denoised latent", "pcc_latent", 4)
    emit("first pass: PCC frames (steps1429)", lambda s: (lambda v: v if isinstance(v, str) else (v[0], 1.0))(val(req, "pcc_vs_S")(s)), 4, thr="posted (arm / B against itself)")
    one("first pass: audio cosine", "audio_cos", 4)

def pulse(req):
    emit("2 PULSE still amp (pulse1432)", val(req, "pulse"), 4, "le", None, thr="seed not higher than B's", g="2 PULSE")

def hedgehog(req, last):
    if CV and not CV.get("text"):   # the two windows are not inside this canvas: each clip on its own still pixels
        emit("1 FLICKER own still area (method)", val(req, "still"), 3, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER")
    else:
        emit("1 FLICKER static_text (method)", val(req, "text"), 3, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER")
        emit("1 FLICKER static_leaves (method)", val(req, "leaves"), 3, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER")
    pulse(req)
    emit("3 HELD FRAMES % (cadence)", val(req, "held"), 1, "le", None, thr="seed not higher than B's", g="3 HELD FRAMES")
    for f in (8, 24, 120):
        emit(f"4 DETAIL whole frame f{f} (perframe)" if CV and not CV.get("fur") else f"4 FUR DETAIL frame {f} (perframe)", val(req, f"fur{f}"), 2, "gt", 0.10, thr="seed not lower than B by 0.10 or more", g="4 FUR DETAIL f8/f24/f120")
    for nm, lab in (("hair", "hair scale (bands finest)"), ("edge", "edge scale (bands mid)")):
        for f in (8, 24, 120):
            emit(f"4 beside: {lab} f{f}", val(req, f"{nm}{f}"), 2, thr="posted: whole frame, 1.00 = start picture")
    if CV and not CV.get("eyes"):
        emit("5 THIN LINES whole frame (crisp c, all)", val(req, "crisp_frame"), 3, "gt", 0.10, thr="seed not lower than B by 0.10 or more", g="5 THIN LINES whole frame")
    else:
        emit("5 THIN LINES eyes (crisp c, all)", val(req, "crisp_eyes"), 3, "gt", 0.10, thr="seed not lower than B by 0.10 or more", g="5 THIN LINES eyes")
        emit("5 beside: quill (crisp c, all)", val(req, "crisp_quill"), 3)
        emit("5 beside: head (crisp c, all)", val(req, "crisp_head"), 3)
    for f in (0, 8, 24, 120):
        emit(f"6 LUMA mean Y frame {f} (dark)", val(req, f"Y{f}"), 1, "abs", 1.0, thr="seed within 1.0 grey level of B", g="6 LUMA f0/f8/f24/f120")
    emit("7 LAST FRAME vs last picture dB", val(req, "psnr_last_vs_last_picture"), 2, "ge", 1.0, thr="seed not over 1.0 dB under B", g="7 LAST FRAME and frame 0")
    emit("7 frame 0 vs start picture dB", val(req, "psnr_first_vs_start_picture"), 2, "ge", 1.0, thr="seed not over 1.0 dB under B", g="7 LAST FRAME and frame 0")
    print("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the pairs, the absdiff and difference videos and the crops named at the end; no number]")

def textcell(req):
    """RULE-add-1633.txt, tx10 (no start picture): still-area flicker of each clip on its own still area, pulse, held
    frames, frame mean luma. Lines 4, 5, 7 of RULE.txt and the known defects need the start picture: not on this cell.
    The pulse is read on the whole frame: scene mo has no pixel that stays put, so pulse1432's still amp is n/a"""
    emit("1 FLICKER still area, own (flicker1633)", val(req, "flick_own"), 4, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER still area")
    emit("1 beside: flicker on B's still area", val(req, "flick_on_base"), 4, thr="posted: both on B's stillest 10%")
    emit("2 PULSE whole frame amp (pulse1633)", val(req, "pulse_whole"), 4, "le", None, thr="seed not higher than B's", g="2 PULSE whole frame")
    emit("2 beside: still amp (pulse1432)", val(req, "pulse"), 4, thr="posted: n/a where no pixel stays put")
    emit("3 HELD FRAMES % (cadence)", val(req, "held"), 1, "le", None, thr="seed not higher than B's", g="3 HELD FRAMES")
    for f in (0, 8, 24, 120):
        emit(f"6 LUMA mean Y frame {f} (dark)", val(req, f"Y{f}"), 1, "abs", 1.0, thr="seed within 1.0 grey level of B", g="6 LUMA f0/f8/f24/f120")

def background(req):
    rows = {s: (jlines(f"{R}/bg/{req}-s{s}.jsonl") or [None])[-1] for s in SEEDS}
    cells, vals, why = [], [], None
    for s, r in rows.items():
        fp = FIRSTP.get(f"{req}-s{s}")
        nr = notrow(fp)
        if nr or not r or not r.get("valid") or r.get("ratio_own") is None:
            cells.append("n/a"); BG[s] = "n/a"
            why = why or f"s{s}: " + (nr or ("no bgstab.py output" if not r else "bgstab: " + r.get("why", "no textured static background in a mask")))
            continue
        if aside(fp):
            cells.append(f"({r['ratio_own']:.3f})"); BG[s] = "n/a"; why = why or f"s{s}: {aside(fp)}"
            continue
        over = r["ratio_own"] > 1.100 + 1e-9   # a mark only: the line is the three-seed mean
        vals.append(r["ratio_own"]); BG[s] = "over" if over else "ok"
        cells.append(f"{r['ratio_own']:.3f}" + ("*" if over else ""))
    m = sum(vals) / len(vals) if vals else None
    BG["verdict"] = "n/a" if m is None else f"OPEN ({len(vals)} of 3 seeds)" if len(vals) < 3 else "HOLD" if m <= 1.100 + 1e-9 else "MISS"
    line("BACKGROUND ratio_own (bgstab)", cells, "n/a" if m is None else f"{m:.4f}", "three-seed mean <= 1.100 (* = seed over)", BG["verdict"], why)

    def sub(key, own):
        def g(s):
            r = rows[s]
            if not r or not r.get("valid"):
                return "no valid bgstab.py row"
            a = r["arm"].get("own", {}) if own else r["arm"]
            return (a[key], r["dense"][key]) if key in a else "no own-mask figure"
        return g
    emit("  swim px a frame (own mask)", sub("swim_mean", True), 3)
    emit("  camera px a frame", sub("cam_px", True), 2)
    emit("  static_frac", sub("static_frac", False), 3, thr="posted, no line of RULE-add-1633")

def info(arm):
    for fp in FIRSTP.values():
        if fp and fp.get(arm):
            i = fp[arm]
            return (f"job {i.get('job')}, tree {str(i.get('tree'))[:12]}, MINIMAX_H3_AGMM_MODE {i.get('agmm_mode_env')}, sol_schedule {i.get('sol_schedule')}, vsa {i.get('vsa_sparsity')}, dynamic_length {i.get('dynamic_length')}, forwards {i.get('forwards')}, "
                    f"decode_tile_overlap {i.get('decode_tile_overlap')} (H3_VAE_TILE_OVERLAP {i.get('overlap_env')}), MINIMAX_H3_QKV_MM_FIDELITY {i.get('qkv_env')}, MINIMAX_H3_FF_UP_MM_FIDELITY {i.get('ff_up_env')}")
    return "no record read"

print(f"QUAL rows, task 1633: arm {SP} ({os.environ.get('QSPL')}) against base {DN} ({os.environ.get('QDNL')}) from the same start noise, {N}, {'cell tx10: text only, no start picture' if TEXT else 'cell fl10: first + last picture'}. Written {time.strftime('%Y-%m-%d %H:%M %Z')} by tt-project/t1633/qual1633.sh.")
print(f"arm  {SP}: {info('sparse')}\nbase {DN}: {info('dense')}")
if TEXT:
    print("Rule: /home/smarton/fasth3/private/flash/RULE-add-1633.txt (its tx10 lines with B = the base arm: still-area flicker of each clip on its own still area, pulse on the whole frame, held frames, frame mean luma; the background line; line 9 is by eye).")
else:
    print("Rule: /home/smarton/fasth3/private/flash/RULE-add-1633.txt (lines 1-7 of RULE.txt with B = the base arm in the place of served, the background line, the known defects KD; line 9 is by eye).")
if CV:
    print(f"Canvas {CV['canvas'][0]}x{CV['canvas'][1]} (T1633_CANVAS; pictures: {R}/pic/): {CV['note']}")
print("Cells are arm/base (B = the base arm). Every line is read per seed: '*' = that seed breaks the threshold against B's value of the same seed. The last column is the row's verdict")
print("(MISS = 2 or 3 seeds break it; OPEN = too few seeds measured to say) and its three seeds. A rule line is all its rows: the LINES block under the rows has the per-seed read and the verdict of each line, and the arm's.")
print("n/a = not computed, the reason at the end of its row ('pair not measured' = the case is missing in an arm or its first pass failed: the log).")
print("First-pass rows decide nothing. The crops and difference videos are opened first.")
print(f"Tool outputs and log: {R}/ (log/qual.log)\n")
REQS = [(REQ, "TEXT REQUEST (scene mo, text only, no start picture, 10 s)" if TEXT else "STREAM REQUEST (hedgehog ex4, first + last picture, 10 s)")]
for req, title in REQS:
    print(f"== {title}: {req}-s44/42/43")
    if not any(k.startswith(req + "-s") for k in FIRSTP):
        print("no pair measured: the case is missing in an arm (log: 'skip')\n")
        continue
    line("row (tool)", ["seed 44", "seed 42", "seed 43"], "3-seed mean", "threshold", f"{'HOLD/MISS':<21}per seed")
    firstpass(req)
    if req.startswith("ex4s"):
        hedgehog(req, req.endswith("-e"))
        background(req)
        emit("KD camera slide: max shift px (sway)", val(req, "sway"), 0, "le_x", 2.0, thr="worse = seed over B's by more than 2 px", g="KD camera slide")
        for f in (8, 24, 120):
            emit(f"KD luma f{f} vs start picture (dark)", val(req, f"Y{f}"), 1, "ge", 1.0, thr="worse = seed over 1.0 grey darker than B", g="KD luma f8/f24/f120")
    else:
        textcell(req)
        background(req)
        print("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the pairs, the absdiff and difference videos and the crops named at the end; no number]")
    print()
print("LINES of RULE-add-1633.txt. A seed misses a line when one of the line's values breaks its threshold against B's value of that seed (n/a: a row of the line has no value")
print("for that seed and no other row of it misses). A line missed on 2 or 3 seeds ends the arm. A known defect worse on 2 of 3 seeds = MISS. The background line is the three-seed mean.")
print(f"  {'line':<38}" + "".join(f"{'seed ' + s:>10}" for s in SEEDS) + "   verdict")
ended, opened = [], []
for g, per in LINES.items():
    st = [(lambda r: "MISS" if "MISS" in r else "n/a" if "n/a" in r or not r else "HOLD")(per.get(s, [])) for s in SEEDS]
    print(f"  {g:<38}" + "".join(f"{word(g, w):>10}" for w in st) + f"   {verdict(st)}")
    ended += [g] if verdict(st).startswith("MISS") else []
    opened += [g] if verdict(st)[:3] in ("OPE", "n/a") else []
if BG:
    print(f"  {'BACKGROUND ratio_own mean <= 1.100':<38}" + "".join(f"{BG.get(s, 'n/a'):>10}" for s in SEEDS) + f"   {BG['verdict']}")
    ended += ["BACKGROUND"] if BG["verdict"] == "MISS" else []
    opened += ["BACKGROUND"] if BG["verdict"][:3] in ("OPE", "n/a") else []
print(f"  {'9 NO NEW ARTIFACT BY EYE':<38}" + f"{'by eye':>10}" * 3 + "   not in this table")
if ended:
    print(f"ARM {SP}: ENDED by " + "; ".join(ended) + ". It does not land; its rows and pairs are reported.")
elif opened or not LINES or not BG:
    print(f"ARM {SP}: OPEN, not read on enough seeds to say: " + ("; ".join(opened) or "nothing measured") + ".")
else:
    print(f"ARM {SP}: no line of this table ends the arm ({'the tx10 lines: flicker, pulse, held frames, luma; the background line' if TEXT else 'lines 1-7, the background line, the known defects'}). Still to read: line 9 by eye, VBench, the gain line.")
print("rows missed, per seed:")
for s in SEEDS:
    print(f"  seed {s}: " + ("; ".join(MISSED[s]) if MISSED.get(s) else "none of the measured rows"))
print("\nNot in this table: VBench (fasth3-score only), the audio's own quality, the TT Console row, the gain line.")
run = text(f"{R}/log/qual.log").rsplit(" qual start: ", 1)[-1].splitlines()[1:]   # this run's lines only
fails = [x.strip() for x in run if " FAILED " in x or " skip " in x]
if fails:
    print("skipped or failed in the log (last 12):\n  " + "\n  ".join(fails[-12:]))
print(f"\nFor looking, each seed (pair = base left, arm right; absdiff = |arm - base| x8 of the same frame; page = the pair over its frame-to-frame difference videos; crop sheets 2x, rows {'base / arm' if TEXT else 'start picture / base / arm'}):")
for req, s in [(r, s) for r, _ in REQS for s in SEEDS]:
    k = f"{req}-s{s}"
    got = [p for p in [f"{R}/look/{k}-pair.mp4", f"{R}/look/{k}-absdiff.mp4", f"{R}/look/{k}-page.mp4", f"{R}/look/{DN}-{k}-diff.mp4", f"{R}/look/{SP}-{k}-diff.mp4"]
           + sorted(glob.glob(f"{R}/look/{k}-*.png")) + sorted(glob.glob(f"{R}/bgviz/{k}.*.jpg")) if os.path.exists(p)]
    print("\n".join(got) if got else f"{k}: nothing written")
EOF
[ -s "$TAB" ] && qual_log "table: $TAB"
qual_log "qual done: $SP against $DN, fail=$fail"
exit $fail
