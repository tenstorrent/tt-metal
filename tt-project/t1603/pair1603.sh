#!/bin/bash
# Task 1603 (from t1526/qual1526.sh: its first pass, its frame-step video x8 and its page; the tools of its rule rows
# are gone), CPU only: one look-at clip and the first-pass numbers of one ON / OFF pair from the same start noise.
#   pair1603.sh <on label> <off label> <token> <out dir>
#   e.g. pair1603.sh flashon-t1603-15 flashoff-t1603-15 mos-z768x1344-n362-f6-t-s44 /home/smarton/fasth3/data/t1526/out/pairs-1603
# Reads <root>/<label>/<label>-<token>.json (frame size, count, bucket), its .mp4 (the frame rate) and the lossless
# frames <root>/<label>/frames/<label>-<token>.yuv; <root> = /home/smarton/fasth3/data/t1526/out (T1603_ROOT replaces it).
# Writes only <out dir>/pair-<token>.mp4, <out dir>/pair-<token>.txt and <out dir>/pair-<token>.log:
#   mp4: top row OFF (left) | ON (right), each labelled "off <bucket> <token>" / "on <bucket> <token>"; below each its own
#        frame-step video: |frame - the frame before| per colour channel, times 8 (its frame 0 is black). One encode
#        from the raw frames: x264 veryfast crf 17 mbtree=0 (qual1526.sh's line), the clip's own frame rate; no
#        scaling, no sharpening.
#   txt: luma PSNR (mean, worst frame), luma PCC per frame (mean, worst), mean luma of ON and OFF at frames 0, 8, 24,
#        120 and the last, the mean of the x8 frame-step video of each (a flicker proxy), PCC of the denoised latent.
# PAIR_MAXFRAMES=<n> keeps to the first n frames (a test). Both heavy steps run through fasth3-cpu here, one at a
# time: start this script plainly, not under fasth3-cpu. Exit 0 when both files are written, 1 when a step failed,
# 2 for a wrong call or a missing input.
set -u
[ $# -eq 4 ] || { echo "usage: pair1603.sh <on label> <off label> <token> <out dir>"; exit 2; }
ON=$1; OFF=$2; TOK=$3; D=$4
T=${T1603_T:-/home/smarton/fasth3/tt-metal/tt-project}   # T1603_T, T1603_PY, T1603_CPU: the copy on the CPU host (cpu1603.sh)
PY=${T1603_PY:-/home/smarton/fasth3/tt-metal/python_env/bin/python}
CPU=${T1603_CPU:-$T/harness/bin/fasth3-cpu}
ROOT=${T1603_ROOT:-/home/smarton/fasth3/data/t1526/out}
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
MAXF=${PAIR_MAXFRAMES:-0}
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
for x in "$ON" "$OFF" "$TOK"; do [[ $x =~ ^[A-Za-z0-9_-]+$ ]] || { echo "not a label or token: $x"; exit 2; }; done
case $TOK in w*) echo "$TOK is a warm-up clip: never a row"; exit 2 ;; esac
[[ $MAXF =~ ^[0-9]+$ ]] || { echo "PAIR_MAXFRAMES: a frame count, not $MAXF"; exit 2; }
on=$ROOT/$ON/$ON-$TOK; off=$ROOT/$OFF/$OFF-$TOK
yon=$ROOT/$ON/frames/$ON-$TOK.yuv; yoff=$ROOT/$OFF/frames/$OFF-$TOK.yuv
miss=
for x in "$on.json" "$yon" "$off.json" "$yoff"; do [ -s "$x" ] || miss="$miss $x"; done
[ -z "$miss" ] || { echo "missing:$miss"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each step below takes it itself
mkdir -p "$D" || exit 3
LOG=$D/pair-$TOK.log
log() { echo "$(TZ=America/Los_Angeles date '+%F %T') $*" | tee -a "$LOG"; }

# the frame size and count of both clips from their json (frames_shape = [frames, height * 3 / 2, width], yuv420)
read -r -d '' GEOM <<'EOF'
import json, os, sys
out = []
for p, y in zip(sys.argv[1:3], sys.argv[3:5]):
    v = json.load(open(p + ".json"))
    v = v[0] if isinstance(v, list) else v
    sh, rq = v.get("frames_shape") or [], v.get("request") or {}
    if len(sh) == 3:
        n, h, w = int(sh[0]), int(sh[1]) * 2 // 3, int(sh[2])
    else:
        n, h, w = int(rq["num_frames"]), int(rq["height"]), int(rq["width"])
    if rq.get("width") and (int(rq["width"]), int(rq["height"])) != (w, h):
        sys.exit(f"{p}.json: frames_shape {sh} is not the request {rq}")
    if v.get("video_format", "yuv420") != "yuv420" or os.path.getsize(y) != n * w * h * 3 // 2:
        sys.exit(f"{y}: {os.path.getsize(y)} bytes, not {n} yuv420 frames of {w}x{h}")
    out.append((w, h, n, v.get("fps") or 24, v.get("bucket") or "", (v.get("noise_sha256") or {}).get("video") or "none"))
a, b = out
if a[:3] != b[:3]:
    sys.exit(f"on is {a[:3]}, off is {b[:3]} (width, height, frames): not a pair")
print(a[0], a[1], a[2], a[3], a[4] or "-", b[4] or "-", "equal" if a[5] == b[5] != "none" else "DIFFERS")
EOF
g=$(python3 -I -c "$GEOM" "$on" "$off" "$yon" "$yoff" 2>> "$LOG") || { log "FAILED geometry: $(tail -n 1 "$LOG")"; exit 2; }
read -r W H N JFPS BON BOFF NOISE <<< "$g"
FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$on.mp4" 2>/dev/null | head -n 1)
FOFF=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$off.mp4" 2>/dev/null | head -n 1)
[[ $FPS =~ ^[0-9]+(/[0-9]+)?$ ]] || { log "no frame rate read from $on.mp4: the json's $JFPS"; FPS=$JFPS; }
[ -z "$FOFF" ] || [ "$FOFF" = "$FPS" ] || log "note: frame rate of off's mp4 is $FOFF, of on's $FPS: on's is used"
USE=$N
[ "$MAXF" -gt 0 ] && [ "$MAXF" -lt "$N" ] && USE=$MAXF
[ "$USE" -ge 2 ] || { log "under 2 frames: no pair"; exit 2; }
LON="on $BON $TOK"; LOFF="off $BOFF $TOK"
[ "$BON" != - ] || LON="on $TOK"
[ "$BOFF" != - ] || LOFF="off $TOK"
log "pair start: $TOK on $ON (bucket $BON) off $OFF (bucket $BOFF), ${W}x${H}, $USE of $N frames, $FPS fps, start noise $NOISE"
fail=0

# the numbers: luma of the lossless frames; the frame-step figure on R, G, B as the video shows it
read -r -d '' NUM <<'EOF'
import os, sys
import numpy as np
on, off, yon, yoff, tok, lon, loff = sys.argv[1:8]
W, H, N, USE = (int(x) for x in sys.argv[8:12])
noise = sys.argv[12]
fs, ys, cw, ch = W * H * 3 // 2, W * H, W // 2, H // 2
A, B = np.memmap(yon, np.uint8, "r"), np.memmap(yoff, np.uint8, "r")

def luma(m, i):
    return m[i * fs:i * fs + ys].astype(np.float32)

def rgb(m, i):
    """BT.601 limited range, each chroma sample repeated 2x2, rounded to 8 bits"""
    f = m[i * fs:(i + 1) * fs]
    y = (f[:ys].reshape(H, W).astype(np.float32) - 16.0) * 1.164383
    u = np.repeat(np.repeat(f[ys:ys + cw * ch].reshape(ch, cw), 2, 0), 2, 1).astype(np.float32) - 128.0
    v = np.repeat(np.repeat(f[ys + cw * ch:].reshape(ch, cw), 2, 0), 2, 1).astype(np.float32) - 128.0
    out = np.stack([y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u])
    return np.clip(np.rint(out), 0, 255).astype(np.int16)

psnr, pcc, step = [], [], {"on": [], "off": []}
prev = {}
for i in range(USE):
    a, b = luma(A, i), luma(B, i)
    d = a - b
    mse = float(np.mean(d * d, dtype=np.float64))
    psnr.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
    x, y = a.astype(np.float64) - a.mean(dtype=np.float64), b.astype(np.float64) - b.mean(dtype=np.float64)
    den = np.sqrt(float(x @ x) * float(y @ y))
    pcc.append(float(x @ y) / den if den else float("nan"))
    for k, m in (("on", A), ("off", B)):
        c = rgb(m, i)
        if k in prev:
            step[k].append(float(np.minimum(np.abs(c - prev[k]) * 8, 255).mean(dtype=np.float64)))
        prev[k] = c
cut = "" if USE == N else f" (the first {USE} of {N}: PAIR_MAXFRAMES)"
print(f"pair {tok}: {lon.split()[0]} = {os.path.basename(on)}, {loff.split()[0]} = {os.path.basename(off)}, labels '{lon}' / '{loff}'")
print(f"frames {W}x{H}, {USE} frames{cut}; start noise sha256 of on and off: {noise}")
print(f"luma PSNR on vs off, dB: mean {np.mean(psnr):.2f}, worst {np.min(psnr):.2f} at frame {int(np.argmin(psnr))} (99.00 = equal frames)")
print(f"luma PCC on vs off, per frame: mean {np.nanmean(pcc):.5f}, worst {np.nanmin(pcc):.5f} at frame {int(np.nanargmin(pcc))}")
for i, name in [(0, "0"), (8, "8"), (24, "24"), (120, "120"), (USE - 1, f"last ({USE - 1})")]:
    if i < USE:
        print(f"mean luma at frame {name}: on {luma(A, i).mean(dtype=np.float64):.3f}  off {luma(B, i).mean(dtype=np.float64):.3f}")
    else:
        print(f"mean luma at frame {name}: not read (past the frames kept)")
print(f"mean of the x8 frame-step video (frames 1 to {USE - 1}, R G B, 0-255; flicker proxy): on {np.mean(step['on']):.3f}  off {np.mean(step['off']):.3f}")
print("  (counted here from the raw frames, BT.601 limited range, chroma repeated; the mp4's own conversion rounds a little differently)")
try:
    x, y = (np.load(p + ".rows.npy").astype(np.float64).ravel() for p in (on, off))
    print(f"PCC of the denoised latent (.rows.npy, whole clip): {np.corrcoef(x, y)[0, 1]:.5f}" if x.size == y.size else f"PCC of the denoised latent: sizes differ ({x.size}, {y.size})")
except Exception as e:
    print(f"PCC of the denoised latent: not read ({type(e).__name__}: {str(e)[:100]})")
EOF
t=$SECONDS
if "$CPU" "$PY" -I -c "$NUM" "$on" "$off" "$yon" "$yoff" "$TOK" "$LON" "$LOFF" "$W" "$H" "$N" "$USE" "$NOISE" > "$D/pair-$TOK.txt.tmp" 2>> "$LOG" </dev/null \
    && [ -s "$D/pair-$TOK.txt.tmp" ]; then
    mv "$D/pair-$TOK.txt.tmp" "$D/pair-$TOK.txt"; log "ok numbers pair-$TOK.txt $((SECONDS - t))s"
else
    rm -f "$D/pair-$TOK.txt.tmp"; log "FAILED numbers"; fail=1
fi

# the clip: off | on over their frame steps. tpad repeats frame 0 once, so the step of frame i sits under frame i.
fsz=$((W / 32)); pad=$((W / 56))
txt="fontfile=$FONT:x=$pad:y=$pad:fontsize=$fsz:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=$((fsz / 4))"
step="tpad=start=1:start_mode=clone,$DIFF,setpts=PTS-STARTPTS"
raw=(-f rawvideo -pix_fmt yuv420p -video_size "${W}x${H}" -framerate "$FPS")
t=$SECONDS
# shellcheck disable=SC2086
if "$CPU" ffmpeg -v error -y -filter_complex_threads 1 "${raw[@]}" -i "$yoff" "${raw[@]}" -i "$yon" -filter_complex \
    "[0:v]split[o0][o1];[1:v]split[n0][n1];[o0]drawtext=text='$LOFF':$txt[a];[n0]drawtext=text='$LON':$txt[b];[o1]$step[c];[n1]$step[d];[a][b]hstack=inputs=2[top];[c][d]hstack=inputs=2[bot];[top][bot]vstack=inputs=2" \
    $X264 -threads 3 -r "$FPS" -frames:v "$USE" -an -f mp4 "$D/pair-$TOK.mp4.tmp" >> "$LOG" 2>&1 </dev/null && [ -s "$D/pair-$TOK.mp4.tmp" ]; then
    mv "$D/pair-$TOK.mp4.tmp" "$D/pair-$TOK.mp4"
    log "ok clip pair-$TOK.mp4 $((SECONDS - t))s: $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_read_frames -of csv=p=0 "$D/pair-$TOK.mp4" 2>&1)"
else
    rm -f "$D/pair-$TOK.mp4.tmp"; log "FAILED clip"; fail=1
fi
log "pair done: $TOK fail=$fail"
exit $fail
