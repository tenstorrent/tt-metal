#!/bin/bash
# post1498.sh: task 1498's post-processing, CPU only, no device, no model. Base (MINIMAX_H3_TO_OUT_ROW_PARALLEL unset:
# flashun1, flashun2) against arm (key = 1: flashrp1), dense HyperFlow Flash, 10 s first + last, seed 44.
# Rules: /home/smarton/fasth3/private/flash/RULE-add-1498.txt and RULE-add-1498-2.txt.
#   /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash /home/smarton/fasth3/tt-metal/tt-project/t1498/post1498.sh
# Run the whole script under fasth3-cpu: it calls its heavy steps plainly, one after the other (no fasth3-cpu inside:
# a second lock of the same task would wait for ever).
# Env: OUT_ROOT (the job's out folder), POST_DIR (must be /home/smarton/fasth3/data/t1498/post*), BASE1, ARM, BASE2
# (labels), REF (the byte-identity reference folder: task 1488's flashon1, job 038), GAIN (difference pictures, 8).
# Parts, each printed to stdout (the summary, also kept as POST_DIR/SUMMARY-1498.txt):
#   1 TIMING and 2 SAME        post1498.py time   (results.jsonl, load.txt, uptime.txt, audio npy bytes)
#   3 FIRST PASS and 4 PICTURE LINES 1-9: the tools of tt-project/t1491/qual1491.sh on ARM clip 1 against BASE1 clip 1,
#     tool outputs under POST_DIR/pic, then post1498.py pic (each line with the spread of RULE-port-add-1488.txt)
#   5 FOR THE EYE              look1498.py (2x fur crops, amplified difference picture) and ffmpeg (difference videos)
# A part that cannot run prints "owed: <part>: <why>" and the script goes on; it ends 0. A rerun skips every tool
# output that is already under POST_DIR/pic (remove that folder to measure again). Reads the job's files, writes only
# under POST_DIR. No VBench here (fasth3-score only).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1498
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                # the start picture the chat-run scripts were run with
SC=/home/smarton/fasth3/private/sharp-chili
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png, ex4-last.png: the pictures the jobs were given
export OUT_ROOT=${OUT_ROOT:-/home/smarton/fasth3/data/t1498/out}
export POST_DIR=${POST_DIR:-/home/smarton/fasth3/data/t1498/post}
export BASE1=${BASE1:-flashun1} ARM=${ARM:-flashrp1} BASE2=${BASE2:-flashun2}
export REF=${REF:-/home/smarton/fasth3/data/t1488/out/flashon1}
GAIN=${GAIN:-8}
K=ex4s-n243-f6-e-s44
BOX=100,330,320,240
SIZE=1344x768
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
case $POST_DIR in *..*) echo "POST_DIR refused: $POST_DIR"; exit 2 ;; /home/smarton/fasth3/data/t1498/post*) ;; *) echo "POST_DIR must be /home/smarton/fasth3/data/t1498/post*, not $POST_DIR"; exit 2 ;; esac
case $GAIN in ''|*[!0-9]*) echo "GAIN must be a whole number, not $GAIN"; exit 2 ;; esac
R=$POST_DIR/pic
mkdir -p "$R"/{clips,fr,first,steps,method,cadence,pf-fur,bands,dark,bgkept,pulse,crisp,log,tmp/exp} "$POST_DIR/look" || exit 3
owed=0
log() { echo "$(TZ=America/Los_Angeles date '+%F %T') $*" >> "$R/log/post.log"; }
owe() { echo "owed: $*"; owed=$((owed + 1)); log "owed: $*"; }

# so <kind> <out> <command...>: the command's stdout is the output.
# fo <kind> <out> <command...>: the command writes the file itself, at the argument that holds @TMP@.
# Both (as qual1491.sh): skipped when <out> is there; written under tmp/ and moved; a failure is owed and returns 1.
so() {
    local k=$1 o=$2 t=$SECONDS tmp; shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o")
    "$@" > "$tmp" 2>> "$R/log/$k.err" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; owe "$k $(basename "$o"): the tool failed ($R/log/$k.err)"; return 1
}
fo() {
    local k=$1 o=$2 t=$SECONDS tmp a; local -a cmd=(); shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o"); rm -f "$tmp"
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    "${cmd[@]}" >> "$R/log/$k.log" 2>&1 </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; owe "$k $(basename "$o"): the tool failed ($R/log/$k.log)"; return 1
}
raw() {  # raw <clip name>: the one export line of every clip (measure1345.py export --arms raw) -> clips/<name>-raw.mp4
    local n=$1 t=$SECONDS
    [ -s "$R/clips/$n-raw.mp4" ] && return 0
    "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$R/tmp/exp/$n-raw.mp4" ] && mv "$R/tmp/exp/$n-raw.mp4" "$R/clips/$n-raw.mp4" && { log "ok export $n $((SECONDS - t))s"; return 0; }
    rm -f "$R/tmp/exp/$n-raw.mp4"; owe "export $n: the raw export failed ($R/log/export.log)"; return 1
}

# first pass of one pair (qual1491.sh's, unchanged): noise sha256 of the two records, luma PSNR of the lossless frames,
# PCC of the denoised latent (.rows.npy), cosine of the sound (.audio.npy)
read -r -d '' FIRST <<'EOF'
import json, os, sys
import numpy as np
dn, sp = sys.argv[1:3]          # <out>/<label>/<label>-<case> of the base and of the arm clip
def rec(p):
    v = json.load(open(p + ".json"))
    return v[0] if isinstance(v, list) else v
def fr(p, ext):
    return os.path.join(os.path.dirname(p), "frames", os.path.basename(p) + ext)
rd, rp = rec(dn), rec(sp)
nd, ns = rd.get("noise_sha256"), rp.get("noise_sha256")
out = {"noise_dense": nd, "noise_sparse": ns, "noise_equal": bool(nd) and nd == ns and all(nd.values()) if isinstance(nd, dict) else bool(nd) and nd == ns}
for k, r in (("dense", rd), ("sparse", rp)):
    out[k] = {x: r.get(x) for x in ("job", "tree", "sol_schedule", "vsa_sparsity", "dynamic_length", "forwards", "call_s", "noise_error")}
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

main() {
    echo "POST 1498, written $(TZ=America/Los_Angeles date '+%F %H:%M %Z') by tt-project/t1498/post1498.sh; files under $POST_DIR"
    rm -f "$POST_DIR/TIME-1498.txt" "$POST_DIR/PIC-1498.txt"
    log "post start: base1 $BASE1 arm $ARM base2 $BASE2 out $OUT_ROOT ref $REF"

    # 1 TIMING, 2 SAME
    "$PY" -I "$D/post1498.py" time 2>> "$R/log/time.err" | tee "$POST_DIR/TIME-1498.txt"
    rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || owe "timing and same: post1498.py time ended $rc ($R/log/time.err)"

    # 3 FIRST PASS, 4 PICTURE LINES: arm clip 1 against base1 clip 1
    d=$BASE1-$K; p=$ARM-$K
    miss=
    for x in "$BASE1/$d.json" "$BASE1/frames/$d.yuv" "$ARM/$p.json" "$ARM/frames/$p.yuv"; do [ -s "$OUT_ROOT/$x" ] || miss="$miss $x"; done
    if [ -n "$miss" ]; then
        echo
        owe "first pass, picture lines 1-9, background row, for the eye: not under $OUT_ROOT:$miss"
    else
        for a in "$BASE1" "$ARM"; do ln -sf "$OUT_ROOT/$a/frames/$a-$K.yuv" "$R/fr/$a-$K.yuv"; ln -sf "$OUT_ROOT/$a/frames/$a-$K.audio.npy" "$R/fr/$a-$K.aud.npy"; done
        so first "$R/first/$K.json" "$PY" -I -c "$FIRST" "$OUT_ROOT/$BASE1/$d" "$OUT_ROOT/$ARM/$p"
        # frame steps, frame 0 and the last frame against the pictures (line 7): base against itself, arm against base
        fo steps "$R/steps/$d.json" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
        fo steps "$R/steps/$p.json" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
        if raw "$d" && raw "$p"; then
            cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
            for n in "$d" "$p"; do
                c=$R/clips/$n-raw.mp4
                echo "$n|HyperFlow Flash ${n%%-*} f6|6|$c" > "$R/tmp/pulse.$n.list"
                fo pulse "$R/pulse/$n.jsonl" "$PY" -I "$PULSE" read @TMP@ "$R/tmp/pulse.$n.list"
                fo method "$R/method/$n-raw.json" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
                so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$PY" -I "$CHAT/cadence.py" "$c"
                so pf-fur "$R/pf-fur/$n-raw.txt" env BOX=$BOX MARGIN=16 "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
                so bands "$R/bands/$n-raw.txt" env MARGIN=16 "$PY" -I "$CHAT/bands.py" "$PIC" "$c"
                so dark "$R/dark/$n-raw.txt" env T1419=1 "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
                so bgkept "$R/bgkept/$n-raw.json" "$PY" -I "$CHAT/bgkept.py" "$c"
            done
            fo crisp "$R/crisp/$K.jsonl" "$PY" -I "$SC/crisp.py" "$PIC" @TMP@ "D=$cd" "P=$cp"
        fi
        "$PY" -I "$D/post1498.py" pic 2>> "$R/log/pic.err" | tee "$POST_DIR/PIC-1498.txt"
        rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || owe "first pass and picture lines table: post1498.py pic ended $rc ($R/log/pic.err)"

        # 5 FOR THE EYE
        echo
        echo "FOR THE EYE (read before line 4 decides; line 9). Difference pictures and videos are x$GAIN."
        "$PY" -I "$D/look1498.py" "$R/fr/$d.yuv" "$R/fr/$p.yuv" "$POST_DIR/look" "$GAIN" "$BASE1" "$ARM" 2>> "$R/log/look.err" \
            || owe "fur crops and difference picture: look1498.py failed ($R/log/look.err)"
        rawin="-f rawvideo -pix_fmt yuv420p -s $SIZE -r 24"
        lut="lutrgb=r=min(val*$GAIN\,255):g=min(val*$GAIN\,255):b=min(val*$GAIN\,255),format=yuv420p"
        # shellcheck disable=SC2086
        fo diffvideo "$POST_DIR/look/arm-minus-base-x$GAIN.mp4" ffmpeg -v error -y -threads 4 $rawin -i "$R/fr/$p.yuv" $rawin -i "$R/fr/$d.yuv" \
            -filter_complex "[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,$lut" $X264 -an @TMP@ \
            && echo "$POST_DIR/look/arm-minus-base-x$GAIN.mp4  (|$ARM - $BASE1| x$GAIN, every frame, from the lossless frames)"
        for n in "$d" "$p"; do   # each arm's frame-step difference video (RULE-port 6.1: frame minus previous, absolute, x8)
            [ -s "$R/clips/$n-raw.mp4" ] || continue
            # shellcheck disable=SC2086
            fo stepdiff "$POST_DIR/look/$n-framestep-x8.mp4" ffmpeg -v error -y -threads 4 -i "$R/clips/$n-raw.mp4" \
                -vf 'format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p' $X264 -an @TMP@ \
                && echo "$POST_DIR/look/$n-framestep-x8.mp4  (frame minus previous, x8)"
            [ "$d" = "$p" ] && break
        done
        [ -s "$R/clips/$d-raw.mp4" ] && echo "raw exports: $R/clips/$d-raw.mp4" && { [ "$d" = "$p" ] || echo "             $R/clips/$p-raw.mp4"; }
    fi
    echo
    owed=$((owed + $(cat "$POST_DIR/TIME-1498.txt" "$POST_DIR/PIC-1498.txt" 2>/dev/null | grep -c 'owed: ')))
    echo "POST 1498 done: $owed line(s) owed above. Tool outputs and logs: $R/ (log/post.log). Not here: VBench (fasth3-score), the audio listen rows, the by-eye read."
    log "post done: owed=$owed"
}
main | tee "$POST_DIR/SUMMARY-1498.txt"
exit 0
