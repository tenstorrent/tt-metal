#!/bin/bash
# Task 1700, CPU only: the picture rows of an arm against the base arm of its own job, same start noise, 243 frames.
# A copy of task 1634's qual1634c.sh (branch ttp/t1634-flash-low-rank-weights-kept-factored-hos, tt-project/t1634/): the
# tools, the export line, the measures and the table rows are the same, so a clip reads the same number in both.
#   qual1700.sh <ARM label> <BASE label> [<case>]
#   <case>  ex4s-n243-f6-e (the default; cell fl10: 10 s first + last picture, hedgehog ex4) or
#           mos-n243-f6-t (cell tx10: 10 s text only, scene mo; no start picture, so only flicker on each clip's own
#           still area, pulse on the whole frame, held frames, frame mean luma, the background line). T1700_CASE works too.
#           sc1s-n243-f6-t: the same text cell on the second scene (sc1), read as mos-n243-f6-t is.
#   T1700_SEEDS  the seeds, one space between (default "44 42 43"; six: "44 42 43 46 47 48")
#   T1700_ROOT   the data root (default /home/smarton/fasth3/data/t1700)
#   T1700_TOOLS  set on the borrowed CPU host (rows1700.sh sets it): the folder the tools are staged in. Then nothing
#                runs through fasth3-cpu: every tool runs as nice -n 19 taskset -c $T1700_CPUS (default 56-63: 8 CPUs,
#                as fasth3-cpu's 16-23, so x264 picks the same thread count and writes the same export), python from
#                $T1700_PY, ffmpeg from $T1700_FFMPEG, 4 maths threads.
#   T1700_SHOW_ROOT  the root named in the table's paths (rows1700.sh: this host's root, where the files are brought)
# Changed against qual1634c.sh: the root, the seeds, the case as an argument, the tool paths on the borrowed host, the
# labels drawn on the clips (by the label's ending: -stock, -lofi-56, -lofi-456, -lofi-3456, -lofi-last, -lr23, -lr23-lofi-56,
# -lr23-lofi-last), the arm fields shown in the table's head (arm, the LoFi key, the low-res keys, the forwards the
# driver's hook forced, build), a 'Seeds:' line and
# a line in the table's head that its thresholds decide nothing in task 1700.
# THE TABLE'S '*', HOLD/MISS, LINES BLOCK AND ARM LINE FOLLOW TASK 1634'S OLD THRESHOLDS AND DECIDE NOTHING HERE: task
# 1700 reads the raw arm/base value of every seed (scatter1700.py --allow ALLOW-rule.json <table>) by RULE.md, per seed.
# An arm is the clips <root>/out/<label>/<label>-<case>-s<seed>.{json,rows.npy} and
# <root>/out/<label>/frames/<label>-<case>-s<seed>.{yuv,audio.npy}. The script links them under <root>/view/<label>/
# with one case name (fx) for both arms and writes only <root>/view, <root>/post/<ARM>-vs-<BASE>/ and the table
# <root>/post/QUAL-<ARM>-vs-<BASE>.txt. The longer arm spec of qual1620.sh still works: <name>=<label>[/<clip prefix>]:<f>.
# For looking, each seed, in <root>/post/<ARM>-vs-<BASE>/look/ (k = <scene>-n243-fx-<e|t>-s<seed>):
#   <k>-pair.mp4     base left, arm right, labelled, 1280 px wide
#   <k>-page.mp4     the pair over the two frame-to-frame difference videos (x8)
#   <k>-absdiff.mp4  |arm - base| x8 of the same frame
#   crop sheets (crops.py: the window's own pixels doubled, no smoothing): fl10 <k>-quills.png, <k>-eyes.png,
#   <k>-chest.png (the chest fur, window 280,480,180,110) at frames 8, 24, 120, rows start picture / base / arm;
#   tx10 <k>-centre.png, -left.png, -right.png, -ground.png at frames 8, 24, 60, 120, 180, 235, rows base / arm.
# In the code SP is the ARM and DN the BASE (names kept from qual1488.sh). A rerun skips every output that is there; a
# failed tool logs "FAILED <what>" and the script goes on (exit 1 at the end). Warm clips (w*) are never read. No VBench
# here: fasth3-score. On blx04 run it through rows1700.sh (the tools then run on yyz2-c31u02), not by hand.
set -u
[ $# -ge 2 ] || { echo "usage: [T1700_SEEDS=\"44 42 43\"] qual1700.sh <ARM label> <BASE label> [ex4s-n243-f6-e|mos-n243-f6-t|sc1s-n243-f6-t]   (a label, or <name>=<label>[/<clip prefix>]:<f4|f6|f8>)"; exit 2; }
CASE=${3:-${T1700_CASE:-ex4s-n243-f6-e}}
[[ $CASE =~ ^(ex4s-(n243|n124|n362)-(f[468])-e|(mos|sc1s)-(n243|n124|n362)-(f[468])-t)$ ]] || { echo "case: ex4s-n243-f6-e (fl10), mos-n243-f6-t or sc1s-n243-f6-t (tx10), not $CASE"; exit 2; }
SCN=${CASE%%-*}; KIND=${CASE##*-}; N=${BASH_REMATCH[2]}${BASH_REMATCH[5]}; CF=${BASH_REMATCH[3]}${BASH_REMATCH[6]}
H=$(cd "$(dirname "$0")" && pwd)
SEEDS=${T1700_SEEDS:-44 42 43}
[[ $SEEDS =~ ^[0-9]+(\ [0-9]+)*$ ]] || { echo "T1700_SEEDS: seeds with one space between, not '$SEEDS'"; exit 2; }
spec() { case $1 in *=*) echo "$1" ;; *) echo "$1=$1:$CF" ;; esac; }     # a label alone: its own name and prefix, the case's forwards
arm() { [[ $1 =~ ^[a-z][a-z0-9-]*=[a-z0-9-]+(/[a-z0-9-]+)?:f[468]$ ]] || { echo "arm: <label> (letters, digits, -) or <name>=<label>[/<clip prefix>]:<f4|f6|f8>, not $1"; exit 2; }; }
A1=$(spec "$1"); A2=$(spec "$2")
arm "$A1"; arm "$A2"
SP=${A1%%=*}; DN=${A2%%=*}; SPL=${A1#*=}; DNL=${A2#*=}
[ "$SP" != "$DN" ] || { echo "arm and base have one name: $SP"; exit 2; }
fw() { local lf; [ "$1" = "$SP" ] && lf=$SPL || lf=$DNL; echo "${lf##*:f}"; }     # forwards of an arm name
txtof() {   # the label drawn on an arm's clip
    case $1 in
        *-lr23-lofi-56) echo "two-thirds first forward and LoFi on forwards 5 and 6" ;;
        *-lr23-lofi-last) echo "two-thirds first forward and LoFi on forward 6" ;;
        *-lofi-3456) echo "LoFi attention on forwards 3 to 6" ;; *-lofi-456) echo "LoFi attention on forwards 4 to 6" ;;
        *-lofi-56) echo "LoFi attention on forwards 5 and 6" ;; *-lofi-last) echo "LoFi attention on forward 6" ;;
        *-lr23) echo "first forward at two-thirds size" ;; *-stock) echo "stock" ;; *) echo "$1" ;;
    esac
}
if [ -n "${T1700_TOOLS:-}" ]; then   # the borrowed CPU host: tools as rows1700.sh staged them, no fasth3-cpu there
    T=$T1700_TOOLS; CHAT=$T/chat-run; SC=$T/sharp-chili; FR=$T/frames
    PY=${T1700_PY:-/mnt/raid/smarton/fasth3-checks/venv/bin/python}
    CPU=(nice -n 19 taskset -c "${T1700_CPUS:-56-63}")
    export PATH=${T1700_FFMPEG:-/mnt/raid/smarton/ttproject-cache/ffmpeg/bin}:$PATH
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
else                                 # blx04: one fasth3-cpu process at a time (nice 19, CPUs 16-23, 4 threads)
    T=/home/smarton/fasth3/tt-metal/tt-project; CHAT=/home/smarton/chat-run; SC=/home/smarton/fasth3/private/sharp-chili
    FR=/home/smarton/fasth3/data/t1444/frames
    PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
    CPU=("$T/harness/bin/fasth3-cpu")
fi
PIC=$CHAT/chili/ex4-first.jpg                # the start picture the chat-run scripts were run with
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py                  # task 1432's file
# FR: ex4-first.png, ex4-last.png: the pictures the jobs were given
ROOT=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}
SHOW=${T1700_SHOW_ROOT:-$ROOT}               # the root the table's paths name
for x in "$PY" "$M5" "$PULSE" "$T/t1429/steps1429.py" "$T/t1577/sway.py" "$T/t990/bgstab.py" "$T/t1538/measure1534.py" "$CHAT/method.py" "$CHAT/cadence.py" \
    "$CHAT/perframe.py" "$CHAT/bands.py" "$CHAT/dark.py" "$PIC" "$SC/crisp.py" "$SC/crops.py" "$SC/bands.py" "$SC/lines.py" "$FR/ex4-first.png" "$FR/ex4-last.png" \
    "$H/pulse1634c.py" "$H/flicker1634c.py"; do
    [ -s "$x" ] || { echo "qual1700: tool or picture missing: $x"; exit 3; }
done
command -v ffmpeg > /dev/null && command -v ffprobe > /dev/null || { echo "qual1700: no ffmpeg / ffprobe on PATH"; exit 3; }
OUT=$ROOT/view
R=$ROOT/post/$SP-vs-$DN
TAB=$ROOT/post/QUAL-$SP-vs-$DN.txt
F=fx
ONLY=${QUAL_ONLY:-}
BOX=100,330,320,240
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X8='lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
DIFF="format=gbrp,tblend=all_mode=difference,$X8"
ABSD="[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,$X8"   # |arm - base| x8, same frame of both
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
case $N in n124) TF=8,24,60,120 ;; n243) TF=8,24,60,120,180,235 ;; *) TF=8,24,60,120,180,235,300,355 ;; esac
# the view: each arm's clips as <arm name>/<arm name>-<case with fx for <f>>-s<seed> (links), so both arms share the case name
for a in "$SP=$SPL" "$DN=$DNL"; do
    nm=${a%%=*}; lf=${a#*=}; lp=${lf%%:*}; lb=${lp%%/*}; px=${lp#*/}; f=${lf##*:}; mkdir -p "$OUT/$nm/frames"   # px = lb without a /
    for s in $SEEDS; do
        b=$px-$SCN-$N-$f-$KIND-s$s; dst=$nm-$SCN-$N-$F-$KIND-s$s
        for e in json rows.npy mp4; do [ -e "$ROOT/out/$lb/$b.$e" ] && ln -sfn "$ROOT/out/$lb/$b.$e" "$OUT/$nm/$dst.$e"; done
        for e in yuv audio.npy; do [ -e "$ROOT/out/$lb/frames/$b.$e" ] && ln -sfn "$ROOT/out/$lb/frames/$b.$e" "$OUT/$nm/frames/$dst.$e"; done
    done
done
[ -d "$OUT/$SP" ] && [ -d "$OUT/$DN" ] || { echo "no $OUT/$SP or no $OUT/$DN"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,fr,first,steps,method,cadence,pf-fur,bands,dark,flicker,pulse,pulsew,crisp,bg,bgviz,sway,look,log,tmp/exp} "$(dirname "$TAB")" || exit 3
fail=0
qual_log() { echo "$(TZ=America/Toronto date '+%F %T') $*" | tee -a "$R/log/qual.log"; }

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
    "${CPU[@]}" "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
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
                                    "overlap_env", "decode_tile_overlap", "agmm_mode_env", "arm", "build", "sdpa_lofi_forwards_env", "sdpa_pv_fidelity_env", "sdpa_arm_ok", "lowres_env", "force_lofi_env")}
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

qual_log "qual start: sparse $SP against dense $DN, $SCN $N $F $KIND, seeds $SEEDS, on $(hostname -s) load $(cut -d" " -f1 /proc/loadavg)${ONLY:+, only $ONLY}"
for req in $SCN-$N-$F-$KIND; do
for s in $SEEDS; do
    k=$req-s$s; d=$DN-$k; p=$SP-$k
    # shellcheck disable=SC2254
    [ -z "$ONLY" ] || case $k in $ONLY) ;; *) continue ;; esac
    miss=
    for x in "$DN/$d.json" "$DN/frames/$d.yuv" "$SP/$p.json" "$SP/frames/$p.yuv"; do [ -s "$OUT/$x" ] || miss="$miss $x"; done
    [ -z "$miss" ] || { qual_log "skip $k: missing$miss"; continue; }
    # frames and sound under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
    for a in "$DN" "$SP"; do ln -sf "$OUT/$a/frames/$a-$k.yuv" "$R/fr/$a-$k.yuv"; ln -sf "$OUT/$a/frames/$a-$k.audio.npy" "$R/fr/$a-$k.aud.npy"; done
    so first "$R/first/$k.json" "${CPU[@]}" "$PY" -I -c "$FIRST" "$OUT/$DN/$d" "$OUT/$SP/$p"
    # frame steps (line 8's hitch), frame 0 and the last frame against the pictures (line 7); D against itself, sparse against D
    first=$FR/ex4-first.png; last=-
    case $req in *-t) first=- ;; *-e) last=$FR/ex4-last.png ;; esac
    fo steps "$R/steps/$d.json" "${CPU[@]}" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" "$first" "$last"
    fo steps "$R/steps/$p.json" "${CPU[@]}" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" "$first" "$last"
    raw "$d" && raw "$p" || continue
    cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
    for n in "$d" "$p"; do
        c=$R/clips/$n-raw.mp4
        echo "$n|HyperFlow Flash ${n%%-*}|$(fw "${n%%-*}")|$c" > "$R/tmp/pulse.$n.list"
        fo pulse "$R/pulse/$n.jsonl" "${CPU[@]}" "$PY" -I "$PULSE" read @TMP@ "$R/tmp/pulse.$n.list"
        case $req in
            ex4s-*)
                fo method "$R/method/$n-raw.json" "${CPU[@]}" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
                so cadence "$R/cadence/$n-raw.txt" env T1419=1 "${CPU[@]}" "$PY" -I "$CHAT/cadence.py" "$c"
                so pf-fur "$R/pf-fur/$n-raw.txt" env BOX=$BOX MARGIN=16 "${CPU[@]}" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
                so bands "$R/bands/$n-raw.txt" env MARGIN=16 "${CPU[@]}" "$PY" -I "$CHAT/bands.py" "$PIC" "$c"
                so dark "$R/dark/$n-raw.txt" env T1419=1 "${CPU[@]}" "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
                so sway "$R/sway/$n-raw.txt" "${CPU[@]}" "$PY" -I "$T/t1577/sway.py" "$c" ;;
            mos-*|sc1s-*)   # tx10: the pulse on the whole frame, held frames, the frame mean luma (dark.py's mean Y line; the picture it is given is not read)
                fo pulsew "$R/pulsew/$n.json" "${CPU[@]}" "$PY" -I "$H/pulse1634c.py" "$(dirname "$PULSE")" @TMP@ "$c"
                so cadence "$R/cadence/$n-raw.txt" env T1419=1 "${CPU[@]}" "$PY" -I "$CHAT/cadence.py" "$c"
                so dark "$R/dark/$n-raw.txt" env T1419=1 "${CPU[@]}" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" ;;
        esac
    done
    case $req in
        ex4s-*) echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
            fo bg "$R/bg/$k.jsonl" "${CPU[@]}" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
            fo crisp "$R/crisp/$k.jsonl" "${CPU[@]}" "$PY" -I "$SC/crisp.py" "$PIC" @TMP@ "D=$cd" "P=$cp" ;;
        *)  echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
            fo bg "$R/bg/$k.jsonl" "${CPU[@]}" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
            # tx10's flicker line: each clip on its own still area (the measure of t1538/flicker_own.py), base first
            fo flicker "$R/flicker/$k.json" "${CPU[@]}" "$PY" -I "$H/flicker1634c.py" "$T/t1538" @TMP@ "$cd" "$cp" ;;
    esac
    if true; then   # for looking: dense left, sparse right; the difference videos; |sparse - dense| x8; the page; the crops
        for n in "$d" "$p"; do
            fo diff "$R/look/$n-diff.mp4" "${CPU[@]}" ffmpeg -v error -y -threads 4 -i "$R/clips/$n-raw.mp4" -vf "$DIFF" $X264 -an @TMP@
        done
        txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
        fo sbs "$R/look/$k-pair.mp4" "${CPU[@]}" ffmpeg -v error -y -threads 4 -i "$cd" -i "$cp" -filter_complex \
            "[0:v]drawtext=text='$(txtof "$DN")':$txt[a];[1:v]drawtext=text='$(txtof "$SP")':$txt[b];[a][b]hstack=inputs=2,scale=1280:-2" $X264 -an @TMP@
        fo absdiff "$R/look/$k-absdiff.mp4" "${CPU[@]}" ffmpeg -v error -y -threads 4 -i "$cp" -i "$cd" -filter_complex "$ABSD" $X264 -an @TMP@
        [ -s "$R/look/$d-diff.mp4" ] && [ -s "$R/look/$p-diff.mp4" ] && [ -s "$R/look/$k-pair.mp4" ] && \
            fo page "$R/look/$k-page.mp4" "${CPU[@]}" ffmpeg -v error -y -threads 4 -i "$R/look/$k-pair.mp4" -i "$R/look/$d-diff.mp4" \
                -i "$R/look/$p-diff.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2,scale=1280:-2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
        case $req in
            ex4s-*) for w in quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110; do
                    fo crops "$R/look/$k-${w%%:*}.png" "${CPU[@]}" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" 8,24,120 "start picture=$FR/ex4-first.png" "$(txtof "$DN")=$cd" "$(txtof "$SP")=$cp"
                done ;;
            *)  for w in centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160; do
                    fo crops "$R/look/$k-${w%%:*}.png" "${CPU[@]}" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" "$TF" "$(txtof "$DN")=$cd" "$(txtof "$SP")=$cp"
                done ;;
        esac
    fi
    qual_log "measured $k"
done
done

# the rows table: one row per rule line and request; cells are sparse/dense
QSPL=$SPL QDNL=$DNL QSEEDS="$SEEDS" QSHOW="$SHOW/post/$SP-vs-$DN" "${CPU[@]}" "$PY" -I - "$R" "$SP" "$DN" "$N" "$F" "$SCN-$N-$F-$KIND" > "$R/tmp/QUAL.txt" 2>> "$R/log/table.err" <<'EOF' && mv "$R/tmp/QUAL.txt" "$TAB" || { qual_log "FAILED table"; fail=1; }
import glob, json, os, re, sys, time
R, SP, DN, N, F, REQ = sys.argv[1:7]
TEXT = REQ.startswith(("mos", "sc1s"))   # the tx10 cell: text only, no start picture
SEEDS = tuple(os.environ.get("QSEEDS", "44 42 43").split())
NS = len(SEEDS)
SHOW = os.environ.get("QSHOW") or R   # the folder the paths in the table name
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
    r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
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
    r["pulse_whole"] = ((jload(f"{R}/pulsew/{n}.json") or {}).get("whole") or {}).get("amp")   # pulse1634c.py
    fl = (jload(f"{R}/flicker/{k}.json") or {}).get("arm" if label == SP else "base") or {}   # flicker1634c.py: one file a pair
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
            for w in ("eyes", "quill", "head"):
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
WHY = {"text": "no method.py output", "leaves": "no method.py output", "pulse": "no pulse1432.py output", "held": "no cadence.py output",
       "flick_own": "no flicker1634c.py output", "flick_on_base": "no flicker1634c.py output", "pulse_whole": "no pulse1634c.py output",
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
    """st: the HOLD / MISS / n/a of seeds 44, 42, 43. PICTURE-RULE.txt: missed on any seed = MISS (t1634). OPEN = a seed
    not measured could still miss"""
    n, bad = sum(w != "n/a" for w in st), sum(w == "MISS" for w in st)
    if not n:
        return "n/a"
    return ("MISS" if bad >= 1 else "OPEN" if n < NS else "HOLD") + (f" ({n} of {NS} seeds)" if n < NS else "")

def word(g, w):
    return {"HOLD": "ok", "MISS": "worse"}.get(w, w) if g.startswith("KD") else w   # a known defect is 'worse' on a seed

def emit(name, get, nd, kind=None, x=None, thr="posted, no threshold", g=None):
    """a row of arm/base cells, read per seed: a seed misses (*) when its own value breaks the threshold against the
    base's value of that seed; the row is a MISS when any seed misses. g = the rule line the row is part of"""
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
             "n/a" if all(e is None for e in eq) else "MISS" if any(e is False for e in eq) else "HOLD" + ("" if all(eq) else f" ({sum(1 for e in eq if e)} of {NS} seeds)"))
    same("first pass: start noise sha256", "noise_equal", "equal, else the pair is no row")
    same("first pass: latent sha256 (records)", "latent_equal", "arm o: equal, else the seed is no row" if SP == "o" else "posted, decides nothing", SP == "o")
    one("first pass: luma PSNR dB (min)", "psnr_mean", 2, lambda fp: f" ({fp.get('psnr_min'):.1f})")
    one("first pass: PCC denoised latent", "pcc_latent", 4)
    emit("first pass: PCC frames (steps1429)", lambda s: (lambda v: v if isinstance(v, str) else (v[0], 1.0))(val(req, "pcc_vs_S")(s)), 4, thr="posted (arm / B against itself)")
    one("first pass: audio cosine", "audio_cos", 4)

def pulse(req):
    emit("2 PULSE still amp (pulse1432)", val(req, "pulse"), 4, "le", None, thr="seed not higher than B's", g="2 PULSE")

def hedgehog(req, last):
    emit("1 FLICKER static_text (method)", val(req, "text"), 3, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER")
    emit("1 FLICKER static_leaves (method)", val(req, "leaves"), 3, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER")
    pulse(req)
    emit("3 HELD FRAMES % (cadence)", val(req, "held"), 1, "le", None, thr="seed not higher than B's", g="3 HELD FRAMES")
    for f in (8, 24, 120):
        emit(f"4 FUR DETAIL frame {f} (perframe)", val(req, f"fur{f}"), 2, "gt", 0.10, thr="seed not lower than B by 0.10 or more", g="4 FUR DETAIL f8/f24/f120")
    for nm, lab in (("hair", "hair scale (bands finest)"), ("edge", "edge scale (bands mid)")):
        for f in (8, 24, 120):
            emit(f"4 beside: {lab} f{f}", val(req, f"{nm}{f}"), 2, thr="posted: whole frame, 1.00 = start picture")
    emit("5 THIN LINES eyes (crisp c, all)", val(req, "crisp_eyes"), 3, "gt", 0.10, thr="seed not lower than B by 0.10 or more", g="5 THIN LINES eyes")
    emit("5 beside: quill (crisp c, all)", val(req, "crisp_quill"), 3)
    emit("5 beside: head (crisp c, all)", val(req, "crisp_head"), 3)
    for f in (0, 8, 24, 120):
        emit(f"6 LUMA mean Y frame {f} (dark)", val(req, f"Y{f}"), 1, "abs", 1.0, thr="seed within 1.0 grey level of B", g="6 LUMA f0/f8/f24/f120")
    emit("7 LAST FRAME vs last picture dB", val(req, "psnr_last_vs_last_picture"), 2, "ge", 1.0, thr="seed not over 1.0 dB under B", g="7 LAST FRAME and frame 0")
    emit("7 frame 0 vs start picture dB", val(req, "psnr_first_vs_start_picture"), 2, "ge", 1.0, thr="seed not over 1.0 dB under B", g="7 LAST FRAME and frame 0")
    print("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the pairs, the absdiff and difference videos and the crops named at the end; no number]")

def textcell(req):
    """PICTURE-RULE.txt, tx10 (no start picture): still-area flicker of each clip on its own still area, pulse, held
    frames, frame mean luma. Lines 4, 5, 7 of RULE.txt and the known defects need the start picture: not on this cell.
    The pulse is read on the whole frame: scene mo has no pixel that stays put, so pulse1432's still amp is n/a"""
    emit("1 FLICKER still area, own (flicker1634c)", val(req, "flick_own"), 4, "ratio", 1.03, thr="seed <= 1.03 x B", g="1 FLICKER still area")
    emit("1 beside: flicker on B's still area", val(req, "flick_on_base"), 4, thr="posted: both on B's stillest 10%")
    emit("2 PULSE whole frame amp (pulse1634c)", val(req, "pulse_whole"), 4, "le", None, thr="seed not higher than B's", g="2 PULSE whole frame")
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
        over = r["ratio_own"] > 1.100 + 1e-9   # t1634: a seed over is a miss
        vals.append(r["ratio_own"]); BG[s] = "over" if over else "ok"
        cells.append(f"{r['ratio_own']:.3f}" + ("*" if over else ""))
    m = sum(vals) / len(vals) if vals else None
    over_any = any(BG.get(s) == "over" for s in SEEDS)   # t1634: a seed over the line is a miss (task 1633: the mean only)
    BG["verdict"] = "n/a" if m is None else "MISS" if over_any or m > 1.100 + 1e-9 else f"OPEN ({len(vals)} of {NS} seeds)" if len(vals) < NS else "HOLD"
    line("BACKGROUND ratio_own (bgstab)", cells, "n/a" if m is None else f"{m:.4f}", "every seed and the mean <= 1.100 (* = over)", BG["verdict"], why)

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
    emit("  static_frac", sub("static_frac", False), 3, thr="posted, no line of PICTURE-RULE.txt")

def info(arm):
    for fp in FIRSTP.values():
        if fp and fp.get(arm):
            i = fp[arm]
            return (f"job {i.get('job')}, tree {str(i.get('tree'))[:12]}, MINIMAX_H3_AGMM_MODE {i.get('agmm_mode_env')}, sol_schedule {i.get('sol_schedule')}, vsa {i.get('vsa_sparsity')}, dynamic_length {i.get('dynamic_length')}, forwards {i.get('forwards')}, "
                    f"decode_tile_overlap {i.get('decode_tile_overlap')} (H3_VAE_TILE_OVERLAP {i.get('overlap_env')}), arm {i.get('arm')} (MINIMAX_H3_SDPA_LOFI_FORWARDS {i.get('sdpa_lofi_forwards_env')}, low-res keys {' '.join(f'{k}={v}' for k, v in sorted((i.get('lowres_env') or {}).items()) if v is not None) or 'none'}, T1700_FORCE_LOFI {i.get('force_lofi_env')}, every forward as the arm asks: {i.get('sdpa_arm_ok')}), build {i.get('build')}")
    return "no record read"

print(f"QUAL rows, task 1700: arm {SP} ({os.environ.get('QSPL')}) against base {DN} ({os.environ.get('QDNL')}) from the same start noise, {N}, {'cell tx10: text only, no start picture' if TEXT else 'cell fl10: first + last picture'}. Written {time.strftime('%Y-%m-%d %H:%M %Z')} by tt-project/t1700/qual1700.sh (task 1634's qual1634c.sh: same tools, export and rows).")
print(f"Seeds: {' '.join(SEEDS)}.")
print("TASK 1700: the thresholds, the '*' marks, the HOLD/MISS words, the LINES block and the ARM line below follow task 1634's old rule and DECIDE NOTHING here.")
print("Task 1700 reads the raw arm/base value of every seed (tt-project/t1700/scatter1700.py --allow tt-project/t1700/ALLOW-rule.json <this file>) by tt-project/t1700/RULE.md, per seed, never by a mean.")
print(f"arm  {SP}: {info('sparse')}\nbase {DN}: {info('dense')}")
if TEXT:
    print("Thresholds: task 1634's old rule tt-project/t1634/PICTURE-RULE.txt (its tx10 lines with B = the base arm: still-area flicker of each clip on its own still area, pulse on the whole frame, held frames, frame mean luma; the background line; line 9 is by eye).")
else:
    print("Thresholds: task 1634's old rule tt-project/t1634/PICTURE-RULE.txt (lines 1-7 of RULE.txt with B = the base arm in the place of served, the background line, the known defects KD; line 9 is by eye).")
print("Cells are arm/base (B = the base arm). Every line is read per seed: '*' = that seed breaks the threshold against B's value of the same seed. The last column is the row's verdict")
print("(MISS = any seed breaks it; OPEN = too few seeds measured to say) and its three seeds. A rule line is all its rows: the LINES block under the rows has the per-seed read and the verdict of each line, and the arm's.")
print("n/a = not computed, the reason at the end of its row ('pair not measured' = the case is missing in an arm or its first pass failed: the log).")
print("First-pass rows decide nothing. The crops and difference videos are opened first.")
print(f"Tool outputs and log: {SHOW}/ (log/qual.log)\n")
REQS = [(REQ, f"TEXT REQUEST (scene {REQ.split('-')[0][:-1]}, text only, no start picture, 10 s)" if TEXT else "STREAM REQUEST (hedgehog ex4, first + last picture, 10 s)")]
for req, title in REQS:
    print(f"== {title}: {req}-s{'/'.join(SEEDS)}")
    if not any(k.startswith(req + "-s") for k in FIRSTP):
        print("no pair measured: the case is missing in an arm (log: 'skip')\n")
        continue
    line("row (tool)", [f"seed {s}" for s in SEEDS], f"{NS}-seed mean", "threshold", f"{'HOLD/MISS':<21}per seed")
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
print("LINES of PICTURE-RULE.txt. A seed misses a line when one of the line's values breaks its threshold against B's value of that seed (n/a: a row of the line has no value")
print("for that seed and no other row of it misses). A line missed on any seed ends the arm. A known defect worse on any seed = MISS. The background line: every seed's ratio and the mean of the seeds.")
print(f"  {'line':<38}" + "".join(f"{'seed ' + s:>10}" for s in SEEDS) + "   verdict")
ended, opened = [], []
for g, per in LINES.items():
    st = [(lambda r: "MISS" if "MISS" in r else "n/a" if "n/a" in r or not r else "HOLD")(per.get(s, [])) for s in SEEDS]
    print(f"  {g:<38}" + "".join(f"{word(g, w):>10}" for w in st) + f"   {verdict(st)}")
    ended += [g] if verdict(st).startswith("MISS") else []
    opened += [g] if verdict(st)[:3] in ("OPE", "n/a") else []
if BG:
    print(f"  {'BACKGROUND ratio_own <= 1.100 a seed':<38}" + "".join(f"{BG.get(s, 'n/a'):>10}" for s in SEEDS) + f"   {BG['verdict']}")
    ended += ["BACKGROUND"] if BG["verdict"] == "MISS" else []
    opened += ["BACKGROUND"] if BG["verdict"][:3] in ("OPE", "n/a") else []
print(f"  {'9 NO NEW ARTIFACT BY EYE':<38}" + f"{'by eye':>10}" * NS + "   not in this table")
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
    print("\n".join(SHOW + p[len(R):] for p in got) if got else f"{k}: nothing written")
EOF
[ -s "$TAB" ] && qual_log "table: $TAB"
qual_log "qual done: $SP against $DN, fail=$fail"
exit $fail
