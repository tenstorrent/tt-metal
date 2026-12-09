#!/bin/bash
# Task 1622, CPU only: the self-check of tools/*1622.py and of qual1622.sh. One fasth3-cpu process at a time.
#   selfcheck1622.sh part1              each original against its copy at 1344x768 (the copy's defaults, and the same
#                                       windows given by hand), on one Flash first + last 10 s n243 pair
#   selfcheck1622.sh syn <WxH>          qual1622.sh end to end on a made-up pair at 1536x672 or 768x1344
#   selfcheck1622.sh bad                qual1622.sh must stop on a wrong rung and on unequal start noise
# Scratch and the text it writes (part1.txt, syn-<WxH>.txt, bad.txt): /home/smarton/fasth3/data/t1622/selfcheck/.
# The pair of part1: /home/smarton/fasth3/data/t1488 is gone from this box, and so are the lossless frames of task
# 1474. What is left of the same request (ex4s n243 f6 e, seed 44, 1344x768) is task 1474's raw exports of flashld1
# (dense) and flashlb1 (sparse) - the 10 s arms rule part C says stand for 1488's. The tools that read lossless frames
# (steps, export, first) get frames decoded from those raw exports: the same bytes for the original and the copy.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
SC=/home/smarton/fasth3/private/sharp-chili
TOOLS=$T/t1622/tools
S=/home/smarton/fasth3/data/t1622/selfcheck
P74=/home/smarton/fasth3/data/t1474
FR44=/home/smarton/fasth3/data/t1444/frames
FR=/home/smarton/fasth3/data/t1622/frames
exec 8>&-
mkdir -p "$S"/{a,b,c,in,log} || exit 3

cat > "$S/in/cmp.py" <<'EOF'
import filecmp, hashlib, json, sys
tool, mode, a, b = sys.argv[1:5]; keys = sys.argv[5:]
def load(p):
    t = open(p, errors="replace").read()
    try:
        return json.loads(t)
    except Exception:
        return [json.loads(x) for x in t.splitlines() if x.strip().startswith("{")]
def flat(v, pre=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from flat(x, f"{pre}.{k}" if pre else str(k))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from flat(x, f"{pre}[{i}]")
    else:
        yield pre, v
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
try:
    same = filecmp.cmp(a, b, shallow=False)
except OSError as e:
    print(f"FAIL {tool} [{mode}]: {e}"); sys.exit(1)
msg, ok = f"bytes {'identical' if same else 'DIFFER'} (sha256 {sha(a)} / {sha(b)})", same
if mode in ("json", "subset"):
    fa, fb = dict(flat(load(a))), dict(flat(load(b)))
    diff = [k for k in fa if k not in fb or fa[k] != fb[k]]
    extra = [k for k in fb if k not in fa]
    ok = not diff and (mode == "subset" or not extra)
    msg += f"; {len(fa)} values of the original, {len(diff)} differ in the copy" + (f" ({diff[:5]})" if diff else "") + (f"; the copy adds {len(extra)}: {extra[:8]}" if extra else "")
    for k in keys:
        hit = [p for p in fa if p.endswith(k)][:1]
        if hit:
            msg += f"; {hit[0]} {fa[hit[0]]} / {fb.get(hit[0])}"
elif mode == "text":
    la, lb = open(a).read().splitlines(), open(b).read().splitlines()
    for k in keys:
        xa, xb = [x for x in la if k in x][:1], [x for x in lb if k in x][:1]
        msg += f"\n      original {xa[0].strip() if xa else None}\n      copy     {xb[0].strip() if xb else None}"
print(f"{'PASS' if ok else 'FAIL'} {tool} [{mode}]: {msg}")
EOF

x() { printf '$ %s\n' "$*" | sed "s|$T/|tt-project/|g" >> "$REP"; "$@" >> "$S/log/run.log" 2>&1 </dev/null; }             # the command writes its file
xo() { local o=$1; shift; printf '$ %s > %s\n' "$*" "$o" | sed "s|$T/|tt-project/|g" >> "$REP"; "$@" > "$o" 2>> "$S/log/run.log" </dev/null; }
same() { "$CPU" "$PY" -I "$S/in/cmp.py" "$@" >> "$REP" 2>&1 </dev/null; }
say() { echo "$*" >> "$REP"; }

part1() {
    REP=$S/part1.txt; : > "$REP"
    local D=flashld1-ex4s-n243-f6-e-s44 P=flashlb1-ex4s-n243-f6-e-s44 K=ex4s-n243-f6-e-s44
    local cd=$P74/post/flashlb1-vs-flashld1/clips/$D-raw.mp4 cp=$P74/post/flashlb1-vs-flashld1/clips/$P-raw.mp4 OLD=$P74/post/flashlb1-vs-flashld1
    local PIC=$CHAT/chili/ex4-first.jpg W1344="eyes:310,395,140,70;quill:250,328,200,72;head:100,330,320,240" n l
    say "PART 1: each original against its copy, 1344x768, $(date -u '+%F %T') UTC. a/ = original, b/ = copy with its defaults, c/ = copy with 1344x768's canvas and windows given by hand."
    say "Clips: $cd (D) and $cp (P). Scratch: $S"
    say ""
    say "-- method.py / method1622.py"
    x "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" "$S/a/method.json" "$cd"
    x "$CPU" "$PY" -I "$TOOLS/method1622.py" "$PIC" "$S/b/method.json" "$cd"
    x env WIN_TEXT=1150,300,192,192 WIN_LEAVES=0,270,192,192 "$CPU" "$PY" -I "$TOOLS/method1622.py" "$PIC" "$S/c/method.json" "$cd"
    same "method (defaults)" json "$S/a/method.json" "$S/b/method.json" static_text static_leaves
    same "method (WIN_TEXT, WIN_LEAVES)" json "$S/a/method.json" "$S/c/method.json" static_text static_leaves
    same "method: original now against task 1474's record" json "$OLD/method/$D-raw.json" "$S/a/method.json" static_text
    say "-- perframe.py / perframe1622.py"
    xo "$S/a/perframe.txt" env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$cd"
    xo "$S/b/perframe.txt" env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$TOOLS/perframe1622.py" "$PIC" "$cd"
    xo "$S/c/perframe.txt" env BOXPX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$TOOLS/perframe1622.py" "$PIC" "$cd"
    same "perframe (BOX)" text "$S/a/perframe.txt" "$S/b/perframe.txt" "detail:"
    same "perframe (BOXPX)" text "$S/a/perframe.txt" "$S/c/perframe.txt" "detail:"
    same "perframe: original now against task 1474's record" text "$OLD/pf-fur/$D-raw.txt" "$S/a/perframe.txt"
    say "-- crisp.py / crisp1622.py"
    rm -f "$S"/{a,b,c}/crisp.jsonl
    x "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" "$S/a/crisp.jsonl" "D=$cd" "P=$cp"
    x "$CPU" "$PY" -I "$TOOLS/crisp1622.py" "$PIC" "$S/b/crisp.jsonl" "D=$cd" "P=$cp"
    x env CANVAS=1344x768 "WIN=$W1344" "$CPU" "$PY" -I "$TOOLS/crisp1622.py" "$PIC" "$S/c/crisp.jsonl" "D=$cd" "P=$cp"
    same "crisp (defaults)" json "$S/a/crisp.jsonl" "$S/b/crisp.jsonl" "[0].win.eyes.c[8]" "[1].win.eyes.c[8]"
    same "crisp (CANVAS, WIN)" json "$S/a/crisp.jsonl" "$S/c/crisp.jsonl" "[0].win.eyes.c[8]"
    same "crisp: original now against task 1474's record" json "$OLD/crisp/$K.jsonl" "$S/a/crisp.jsonl" "[0].win.eyes.c[8]"
    say "-- crops.py / crops1622.py"
    x "$CPU" "$PY" -I "$SC/crops.py" "$S/a/crops.png" 240,280,240,90 8,24,120 "start picture=$FR44/ex4-first.png" "dense=$cd" "sparse=$cp"
    x "$CPU" "$PY" -I "$TOOLS/crops1622.py" "$S/b/crops.png" 240,280,240,90 8,24,120 "start picture=$FR44/ex4-first.png" "dense=$cd" "sparse=$cp"
    x env CANVAS=1344x768 "$CPU" "$PY" -I "$TOOLS/crops1622.py" "$S/c/crops.png" 240,280,240,90 8,24,120 "start picture=$FR44/ex4-first.png" "dense=$cd" "sparse=$cp"
    same "crops (defaults)" bytes "$S/a/crops.png" "$S/b/crops.png"
    same "crops (CANVAS)" bytes "$S/a/crops.png" "$S/c/crops.png"
    say "-- pulse1432.py / pulse1622.py"
    echo "$D|HyperFlow Flash flashld1 f6|6|$cd" > "$S/in/pulse.list"
    rm -f "$S"/{a,b,c}/pulse.jsonl
    x "$CPU" "$PY" -I "$T/t1438/pulse1432.py" read "$S/a/pulse.jsonl" "$S/in/pulse.list"
    x "$CPU" "$PY" -I "$TOOLS/pulse1622.py" read "$S/b/pulse.jsonl" "$S/in/pulse.list"
    x env CANVAS=1344x768 FUR=100,330,320,240 SIGN=1150,300,192,192 "$CPU" "$PY" -I "$TOOLS/pulse1622.py" read "$S/c/pulse.jsonl" "$S/in/pulse.list"
    same "pulse (defaults)" json "$S/a/pulse.jsonl" "$S/b/pulse.jsonl" still.amp fur.amp sign.amp
    same "pulse (CANVAS, FUR, SIGN)" json "$S/a/pulse.jsonl" "$S/c/pulse.jsonl" still.amp
    same "pulse: original now against task 1474's record" json "$OLD/pulse/$D.jsonl" "$S/a/pulse.jsonl" still.amp
    say "-- lossless frames for steps, export and first: decoded from the two raw exports (stand-in: the real ones are gone)"
    for n in "$D" "$P"; do
        l=${n%%-*}
        mkdir -p "$S/in/out/$l/frames"
        [ -s "$S/in/$n.yuv" ] || x "$CPU" ffmpeg -v error -y -threads 4 -i "$OLD/clips/$n-raw.mp4" -f rawvideo -pix_fmt yuv420p "$S/in/$n.yuv"
        ln -sf "$P74/out/$l/frames/$n.audio.npy" "$S/in/$n.aud.npy"
        ln -sf "$P74/out/$l/$n.json" "$S/in/out/$l/$n.json"; ln -sf "$P74/out/$l/$n.rows.npy" "$S/in/out/$l/$n.rows.npy"
        ln -sf "$S/in/$n.yuv" "$S/in/out/$l/frames/$n.yuv"; ln -sf "$P74/out/$l/frames/$n.audio.npy" "$S/in/out/$l/frames/$n.audio.npy"
    done
    say "-- steps1429.py / steps1622.py"
    x "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows "$S/a/steps.json" "$S/in/$D.yuv" "$S/in/$P.yuv" "$FR44/ex4-first.png" "$FR44/ex4-last.png"
    x "$CPU" "$PY" -I "$TOOLS/steps1622.py" rows "$S/b/steps.json" "$S/in/$D.yuv" "$S/in/$P.yuv" "$FR44/ex4-first.png" "$FR44/ex4-last.png"
    x env CANVAS=1344x768 "$CPU" "$PY" -I "$TOOLS/steps1622.py" rows "$S/c/steps.json" "$S/in/$D.yuv" "$S/in/$P.yuv" "$FR44/ex4-first.png" "$FR44/ex4-last.png"
    same "steps (defaults)" json "$S/a/steps.json" "$S/b/steps.json" psnr_first_vs_start_picture psnr_last_vs_last_picture pcc_vs_S
    same "steps (CANVAS)" json "$S/a/steps.json" "$S/c/steps.json" psnr_first_vs_start_picture
    say "-- measure1345.py export / export1622.py export"
    mkdir -p "$S"/{a,b,c}/exp
    x "$CPU" "$PY" -I "$T/t1345/measure1345.py" export "$S/in/$D.yuv" "$FR44/ex4-first.png" "$S/a/exp" --arms raw
    x "$CPU" "$PY" -I "$TOOLS/export1622.py" export "$S/in/$D.yuv" "$FR44/ex4-first.png" "$S/b/exp" --arms raw
    x env CANVAS=1344x768 "$CPU" "$PY" -I "$TOOLS/export1622.py" export "$S/in/$D.yuv" "$FR44/ex4-first.png" "$S/c/exp" --arms raw
    same "export (defaults)" bytes "$S/a/exp/$D-raw.mp4" "$S/b/exp/$D-raw.mp4"
    same "export (CANVAS)" bytes "$S/a/exp/$D-raw.mp4" "$S/c/exp/$D-raw.mp4"
    say "-- qual1488.sh's first-pass code (its FIRST text, cut out of the script) / first1622.py first"
    sed -n "/^read -r -d '' FIRST <<'EOF'\$/,/^EOF\$/p" "$T/t1488/qual1488.sh" | sed '1d;$d' > "$S/in/first_orig.py"
    xo "$S/a/first.json" "$CPU" "$PY" -I "$S/in/first_orig.py" "$S/in/out/flashld1/$D" "$S/in/out/flashlb1/$P"
    xo "$S/b/first.json" "$CPU" "$PY" -I "$TOOLS/first1622.py" first "$S/in/out/flashld1/$D" "$S/in/out/flashlb1/$P"
    same "first" subset "$S/a/first.json" "$S/b/first.json" psnr_mean pcc_latent audio_cos noise_equal
    say "   (task 1474's record of this pair, from the real lossless frames: $(grep -o '"frames".*' "$OLD/first/$K.json"))"
    say "-- first1622.py valid on this pair: must refuse it (task 1474's clip json has no bucket)"
    xo "$S/b/valid.txt" "$CPU" "$PY" -I "$TOOLS/first1622.py" valid "$S/in/out/flashld1/$D" "$S/in/out/flashlb1/$P" 82688 77824 1344x768
    rc=$?
    say "$([ $rc = 3 ] && echo PASS || echo FAIL) valid (refusal): exit $rc (3 = not valid); $(grep -c '^NOT VALID' "$S/b/valid.txt") NOT VALID lines, the first: $(grep -m1 '^NOT VALID' "$S/b/valid.txt")"
    say ""
    say "PART 1 done $(date -u '+%F %T') UTC: $(grep -c '^PASS' "$REP") PASS, $(grep -c '^FAIL' "$REP") FAIL"
    cat "$REP"
}

syn() {  # a made-up pair of cell fl10-<WxH>: frame 0 = the fitted start picture, frames 1..241 = it under light moving
         # noise (another draw in each arm), frame 242 = the fitted last picture; then qual1622.sh end to end on it
    local SIZE=$1 W=${1%x*} H=${1#*x} CELL=fl10-$1 arm seed n dir t0
    REP=$S/syn-$SIZE.txt; : > "$REP"
    say "SYNTHETIC $SIZE, $(date -u '+%F %T') UTC: qual1622.sh $CELL end to end on a made-up pair under $S/syn/"
    for arm in off on; do
        n=flash$arm-t1622-$CELL-ex4s-z$SIZE-n243-f6-e-s44; dir=$S/syn/out/flash$arm-t1622-$CELL
        seed=11; [ $arm = on ] && seed=22
        mkdir -p "$dir"/{frames,noise}
        if [ ! -s "$dir/frames/$n.yuv" ]; then
            x "$CPU" ffmpeg -v error -y -threads 4 -i "$FR/ex4-first-z$SIZE.png" -frames:v 1 -f rawvideo -pix_fmt yuv420p "$S/syn/f0.yuv"
            x "$CPU" ffmpeg -v error -y -threads 4 -loop 1 -framerate 24 -i "$FR/ex4-first-z$SIZE.png" -vf "format=yuv420p,noise=alls=6:allf=t:all_seed=$seed" -frames:v 241 -f rawvideo -pix_fmt yuv420p "$S/syn/mid.yuv"
            x "$CPU" ffmpeg -v error -y -threads 4 -i "$FR/ex4-last-z$SIZE.png" -frames:v 1 -f rawvideo -pix_fmt yuv420p "$S/syn/f242.yuv"
            cat "$S/syn/f0.yuv" "$S/syn/mid.yuv" "$S/syn/f242.yuv" > "$dir/frames/$n.yuv"; rm -f "$S/syn/f0.yuv" "$S/syn/mid.yuv" "$S/syn/f242.yuv"
        fi
        "$CPU" "$PY" -I - "$dir" "$n" "$arm" "$W" "$H" >> "$S/log/run.log" 2>&1 <<'EOF'
import json, sys
import numpy as np
d, n, arm, W, H = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
bucket = 77824 if arm == "on" else 82688
noise = {"video": "ab" * 32, "audio": "cd" * 32}
rec = {"job": "selfcheck", "tree": "synthetic-not-a-render", "clip": n, "case": "ex4s", "seed": 44, "forwards": 6, "bucket": bucket, "buckets_seen": [bucket],
       "noise_sha256": noise, "noise_error": None, "frames_shape": [243, H * 3 // 2, W], "host": "blx04 (synthetic)", "call_s": 0.0}
json.dump(rec, open(f"{d}/{n}.json", "w"))
open(f"{d}/results.jsonl", "w").write(json.dumps({"at": "2026-12-09T09:00:00Z", "job": "selfcheck", "model": "synthetic", **rec}) + "\n")
json.dump({"video": {"sha256_of_bytes": noise["video"]}, "audio": {"sha256_of_bytes": noise["audio"]}}, open(f"{d}/noise/SYN-first_last-n243-s44.json", "w"))
g = np.random.default_rng(5)
base, snd = g.standard_normal(4096).astype(np.float32), g.standard_normal(48000).astype(np.float32)
k = np.random.default_rng(1 if arm == "on" else 2)
np.save(f"{d}/{n}.rows.npy", base + 0.1 * k.standard_normal(4096).astype(np.float32))
np.save(f"{d}/frames/{n}.audio.npy", snd + 0.1 * k.standard_normal(48000).astype(np.float32))
EOF
    done
    t0=$SECONDS
    printf '$ %s\n' "env QUAL1622_OUT=$S/syn/out QUAL1622_POST=$S/syn/post QUAL1622_PRIV=$S/syn/priv QUAL1622_BOX=synthetic-no-box QUAL1622_COMMIT=synthetic bash tt-project/t1622/qual1622.sh $CELL" >> "$REP"
    env QUAL1622_OUT="$S/syn/out" QUAL1622_POST="$S/syn/post" QUAL1622_PRIV="$S/syn/priv" QUAL1622_BOX=synthetic-no-box QUAL1622_COMMIT=synthetic bash "$T/t1622/qual1622.sh" "$CELL" > "$S/log/qual-$SIZE.out" 2>&1 </dev/null
    say "exit $? after $((SECONDS - t0)) s; its log lines:"
    sed 's/^/    /' "$S/syn/post/$CELL/log/qual.log" | grep -v '^    [{O ]\|^    start noise\|^        ' | cut -c1-260 >> "$REP"
    say "its table $S/syn/priv/QUAL-$CELL.txt:"
    sed 's/^/    /' "$S/syn/priv/QUAL-$CELL.txt" | cut -c1-330 >> "$REP"
    # the look files: size and frame count; the difference half of the stack at frames 0, 241, 242
    say "look files (width,height,frames):"
    for n in "$S/syn/priv"/*"$CELL"*.mp4; do
        say "    $(basename "$n"): $("$CPU" ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,nb_read_frames -of csv=p=0 "$n" </dev/null 2>&1)"
    done
    n=$S/syn/priv/flashon-t1622-$CELL-ex4s-z$SIZE-n243-f6-e-s44-raw-over-diff.mp4
    mkdir -p "$S/syn/chk"; rm -f "$S/syn/chk/$SIZE"-*.png
    x "$CPU" ffmpeg -v error -y -threads 4 -i "$n" -vf "select=eq(n\,0)+eq(n\,1)+eq(n\,241)+eq(n\,242)" -vsync 0 "$S/syn/chk/$SIZE-%d.png"
    "$CPU" "$PY" -I - "$S/syn/chk/$SIZE" "$H" >> "$REP" 2>&1 <<'EOF'
import sys
import numpy as np
from PIL import Image
for i, f in zip((1, 2, 3, 4), (0, 1, 241, 242)):
    a = np.asarray(Image.open(f"{sys.argv[1]}-{i}.png").convert("L"), dtype=np.float32)
    print(f"    stack frame {f}: {a.shape[1]}x{a.shape[0]}, mean of the difference half (the lowest {sys.argv[2]} rows) {a[-int(sys.argv[2]):].mean():.1f}, of the colour half {a[56:-int(sys.argv[2])].mean():.1f}")
EOF
    # control: what the 1344x768 original does with this canvas (same byte count, no error)
    say "control: the original steps1429.py (1344x768 fixed) on the same $SIZE frames:"
    n=flashon-t1622-$CELL-ex4s-z$SIZE-n243-f6-e-s44
    x "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows "$S/syn/chk/steps-orig-$SIZE.json" "$S/syn/post/$CELL/fr/flashoff-t1622-$CELL-ex4s-z$SIZE-n243-f6-e-s44.yuv" "$S/syn/post/$CELL/fr/$n.yuv" "$FR/ex4-first-z$SIZE.png" "$FR/ex4-last-z$SIZE.png"
    say "    exit $?; original: $(grep -o '"psnr_first_vs_start_picture": [0-9.]*, "psnr_last_vs_last_picture": [0-9.]*' "$S/syn/chk/steps-orig-$SIZE.json" 2>&1)"
    say "    copy with CANVAS=$SIZE: $(grep -o '"psnr_first_vs_start_picture": [0-9.]*, "psnr_last_vs_last_picture": [0-9.]*' "$S/syn/post/$CELL/steps/$n.json" 2>&1)"
    say "SYNTHETIC $SIZE done $(date -u '+%F %T') UTC"
    cat "$REP"
}

bad() {  # the valid-arm stop: the 1536x672 made-up pair with ON's rung wrong, then with ON's start noise changed
    local CELL=fl10-1536x672 v arm n rc
    REP=$S/bad.txt; : > "$REP"
    say "VALID-ARM STOP, $(date -u '+%F %T') UTC: qual1622.sh $CELL on the made-up 1536x672 pair with one thing wrong in ON's clip json"
    for v in rung noise; do
        rm -rf "$S/syn/bad-$v"
        for arm in off on; do
            n=flash$arm-t1622-$CELL
            mkdir -p "$S/syn/bad-$v/out/$n"
            for f in frames noise results.jsonl "$n-ex4s-z1536x672-n243-f6-e-s44.rows.npy"; do ln -s "$S/syn/out/$n/$f" "$S/syn/bad-$v/out/$n/$f"; done
            cp "$S/syn/out/$n/$n-ex4s-z1536x672-n243-f6-e-s44.json" "$S/syn/bad-$v/out/$n/"
        done
        n=$S/syn/bad-$v/out/flashon-t1622-$CELL/flashon-t1622-$CELL-ex4s-z1536x672-n243-f6-e-s44.json
        if [ $v = rung ]; then sed -i 's/"bucket": 77824/"bucket": 82688/' "$n"; else sed -i 's/"video": "abab/"video": "ffab/' "$n"; fi
        env QUAL1622_OUT="$S/syn/bad-$v/out" QUAL1622_POST="$S/syn/bad-$v/post" QUAL1622_PRIV="$S/syn/bad-$v/priv" bash "$T/t1622/qual1622.sh" "$CELL" > "$S/log/qual-bad-$v.out" 2>&1 </dev/null
        rc=$?
        say "$([ $rc = 4 ] && [ ! -e "$S/syn/bad-$v/priv/QUAL-$CELL.txt" ] && echo PASS || echo FAIL) stop on wrong $v: exit $rc (4 = stopped as not valid), table written: $([ -e "$S/syn/bad-$v/priv/QUAL-$CELL.txt" ] && echo yes || echo no)"
        grep 'NOT VALID\|STOP' "$S/log/qual-bad-$v.out" | cut -c1-300 | sed 's/^/    /' >> "$REP"
    done
    cat "$REP"
}

case ${1:-} in
    part1) part1 ;;
    syn) case ${2:-} in 1536x672|768x1344) syn "$2" ;; *) echo "usage: selfcheck1622.sh syn <1536x672|768x1344>"; exit 2 ;; esac ;;
    bad) bad ;;
    *) echo "usage: selfcheck1622.sh part1 | syn <1536x672|768x1344> | bad"; exit 2 ;;
esac
