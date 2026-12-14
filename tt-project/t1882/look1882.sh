#!/bin/bash
# task 1882: the look of one label of rendered clips (RULE.txt of nvidia-schedule: background stability, first-pass
# PSNR / PCC, six-frame sheets, 2x crops, labelled playable pairs).
# usage: look1882.sh <label> [seed ...]      seeds default 42 43 44. Start it WITHOUT fasth3-cpu: each batch takes
# fasth3-cpu itself (one process at a time; a second call of the task waits on the lock).
# A clip is used only when its sha256 is the line of box-sha256.txt; others are skipped with a line. A finished
# output is skipped on a re-run. A failed step prints a line and the script goes on. Raw exports are only read.
set -u
L=${1:?usage: look1882.sh <label> [seed ...]}
shift
SEEDS=${*:-42 43 44}
ROOT=/home/smarton/fasth3/tt-metal
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY=$ROOT/python_env/bin/python
BG=$ROOT/tt-project/t990/bgstab.py     # the script /home/smarton/fasth3/private/background-stability/TOOL names
D=/home/smarton/fasth3/data/flash-sol/nvidia-schedule
P=/home/smarton/fasth3/private/flash-sol/nvidia-schedule
SHA=$D/box-sha256.txt
CROPS=/home/smarton/fasth3/private/sharp-chili/crops.py
PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
case "$L" in
    t1882at-served) K=st1s F=6 E=t ARM=d0 TW=d5 KIND=text TWIS=R6 ARMTXT="A: NVIDIA schedule 6f" TWTXT="6-step dense" ;;
    t1882bt-served) K=st1s F=4 E=t ARM=d0 TW=d3 KIND=text TWIS=R4 ARMTXT="B: NVIDIA schedule 4f" TWTXT="4-step dense" ;;
    t1882ct-served) K=st1s F=4 E=t ARM=d0-r TW=d3-r KIND=text TWIS= ARMTXT="C: NVIDIA schedule 4f" TWTXT="C's own 4-step dense twin" ;;
    t1882bf-served) K=ex4s F=4 E=e ARM=d0 TW=d3 KIND=firstlast TWIS=R4 ARMTXT="B: NVIDIA schedule 4f" TWTXT="4-step dense" ;;
    t1882af-served) K=ex4s F=6 E=e ARM=d0 TW=d5 KIND=firstlast TWIS=R6 ARMTXT="A: NVIDIA schedule 6f" TWTXT="6-step dense" ;;
    *) echo "look1882: unknown label $L" >&2; exit 2 ;;
esac
if [ $KIND = text ]; then
    r6() { echo "$D/t1882at-served/t1882at-served-st1s-n243-f6-t-s$1-d5.mp4"; }
    r4() { echo "$D/t1882bt-served/t1882bt-served-st1s-n243-f4-t-s$1-d3.mp4"; }
    WIN=512,284,320,200      # a centre window (1344x768 units)
else
    r6() { echo "$D/t1882af-served/t1882af-served-ex4s-n243-f6-e-s$1-d5.mp4"; }
    r4() { echo "$D/t1882bf-served/t1882bf-served-ex4s-n243-f4-e-s$1-d3.mp4"; }
    WIN=1150,300,192,192     # the sign-text window of chat-run/first.py (task 1801's fixed window)
fi
R=$P/reads/$L
mkdir -p "$R/tmp" "$R/bgviz" "$P/sheets" "$P/crops" "$P/pairs" || exit 1
MAN=$R/tmp/manifest.$$
: > "$MAN"
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) look1882 $L: $*"; }

declare -A OKC
complete() { # clip -> 0 when its sha256 is the box's line for <label>/<file>
    local f=$1 rel want got
    [ -n "${OKC[$f]:-}" ] && return "${OKC[$f]}"
    OKC[$f]=1
    [ -s "$f" ] || return 1
    rel=${f#"$D"/}
    want=$(awk -v r="$rel" '$2 == r || $2 == "*" r { print $1; exit }' "$SHA" 2>/dev/null)
    [ -n "$want" ] || return 1
    got=$(sha256sum "$f" | cut -d' ' -f1)
    [ "$got" = "$want" ] && OKC[$f]=0
    return "${OKC[$f]}"
}

fo() { # fo <name> <out> <command with @TMP@>: runs it through fasth3-cpu unless <out> is there
    local name=$1 out=$2 tmp a rc
    shift 2
    [ -s "$out" ] && { say "have $name $(basename "$out")"; return 0; }
    tmp=${out%.*}.tmp$$.${out##*.}
    local cmd=()
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    rm -f "$tmp"
    "$CPU" "${cmd[@]}" > "$R/tmp/$name.log" 2>&1 < /dev/null
    rc=$?
    if [ $rc -eq 0 ] && [ -s "$tmp" ]; then mv "$tmp" "$out" && say "made $name $(basename "$out")"; return 0; fi
    rm -f "$tmp"
    say "FAILED $name (rc $rc): $(tail -n 1 "$R/tmp/$name.log" | cut -c1-200)"
    return 1
}

read -r -d '' PYCODE <<'EOF'
import json, os, sys, time
mode = sys.argv[1]

def frames(p):
    import cv2
    c = cv2.VideoCapture(p)
    while True:
        ok, f = c.read()
        if not ok:
            break
        yield f

if mode == "psnr":   # psnr OUT DENSE ARM: luma (grey from BGR), per frame, mean over frames
    import cv2, numpy as np
    out, a, b = sys.argv[2:5]
    ps, pc = [], []
    for fa, fb in zip(frames(a), frames(b)):
        ya, yb = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float64) for f in (fa, fb))
        mse = ((ya - yb) ** 2).mean()
        ps.append(99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)))
        da, db = ya - ya.mean(), yb - yb.mean()
        den = float(np.sqrt((da * da).sum() * (db * db).sum()))
        pc.append(float((da * db).sum() / den) if den > 0 else 1.0)
    if not ps:
        sys.exit("no frames")
    json.dump({"frames": len(ps), "psnr_mean": round(float(np.mean(ps)), 3), "psnr_min": round(min(ps), 3),
               "pcc_mean": round(float(np.mean(pc)), 4), "pcc_min": round(min(pc), 4),
               "on": "luma (grey from BGR) of the raw exports, per frame, mean over frames", "dense": a, "arm": b}, open(out, "w"))
elif mode == "sheet":   # sheet OUT TITLE DENSE_LABEL DENSE ARM_LABEL ARM
    import cv2, numpy as np
    out, title = sys.argv[2:4]
    want = (0, 8, 24, 60, 120, 240)
    rows = []
    for label, clip in (sys.argv[4:6], sys.argv[6:8]):
        got = {i: f for i, f in enumerate(frames(clip)) if i in want}
        tiles = []
        for i in want:
            t = cv2.resize(got[i], (448, 252), interpolation=cv2.INTER_AREA) if i in got else np.zeros((252, 448, 3), np.uint8)
            bar = np.zeros((24, 448, 3), np.uint8)
            cv2.putText(bar, "%s  frame %d" % (label, i), (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, t]))
        rows.append(np.hstack(tiles))
    head = np.zeros((26, rows[0].shape[1], 3), np.uint8)
    cv2.putText(head, title, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out, np.vstack([head] + rows)) or sys.exit("write failed")
elif mode == "sum":   # sum LABEL KIND MANIFEST TXT JSON
    label, kind, man, txt, js = sys.argv[2:7]
    os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
    seeds = {}
    for ln in open(man):
        s, what, name, val = ln.rstrip("\n").split("\t")
        seeds.setdefault(s, {"pairs": {}, "one": {}, "files": {}, "skipped": []})
        d = seeds[s]
        if what in ("pair", "one", "psnr"):
            try:
                row = json.loads(open(val).readline())
            except Exception:
                d["skipped"].append("%s %s unread" % (what, name)); continue
            if what == "pair":
                dn, ar = row.get("dense", {}), row.get("arm", {})
                own = ar.get("own", {})
                d["pairs"][name] = {"valid": row.get("valid"), "stride": dn.get("stride"), "ratio_own": row.get("ratio_own"), "ratio_mean": row.get("ratio_mean"), "mask_iou": ar.get("mask_iou"),
                                    "dense": {k: dn.get(k) for k in ("swim_mean", "swim_p95", "cam_px", "static_frac")},
                                    "arm_own_mask": {"swim_mean": own.get("swim_mean"), "swim_p95": own.get("swim_p95"), "cam_px": own.get("cam_px"), "static_frac": ar.get("static_frac")},
                                    "arm_dense_mask": {k: ar.get(k) for k in ("swim_mean", "swim_p95", "cam_px")}, "why": row.get("why"), "rows": val}
            elif what == "one":
                d["one"][name] = {k: row.get(k) for k in ("valid", "swim_mean", "swim_p95", "cam_px", "static_frac", "stride")}
            else:
                d["psnr"] = {k: row.get(k) for k in ("frames", "psnr_mean", "psnr_min", "pcc_mean", "pcc_min", "on")}
        elif what == "file":
            d["files"][name] = val
        else:
            d["skipped"].append(val)
    note = "text: arm may be another picture than its twin" if kind == "text" else "first + last"
    out = ["look %s (%s), %s PST. bgstab.py on the raw exports (as task 1801). Pair: dense > arm in its own mask." % (label, note, time.strftime("%H:%M %m-%d")),
           "ratio_own over 1.10 = the tool's miss line (a number, no verdict). PSNR / PCC: luma, per frame, mean, arm against its own-job twin."]
    f = lambda v: "-" if v is None else ("%g" % v)
    for s in sorted(seeds):
        d = seeds[s]
        for n, p in d["pairs"].items():
            a, b = p["dense"], p["arm_own_mask"]
            out.append("s%s arm / %s: swim_mean %s > %s, swim_p95 %s > %s, cam_px %s > %s, static_frac %s > %s, ratio_own %s, mask_iou %s%s" % (
                s, n, f(a["swim_mean"]), f(b["swim_mean"]), f(a["swim_p95"]), f(b["swim_p95"]), f(a["cam_px"]), f(b["cam_px"]), f(a["static_frac"]), f(b["static_frac"]),
                f(p["ratio_own"]), f(p["mask_iou"]), "" if p["valid"] else " (NOT VALID%s)" % (": " + p["why"] if p.get("why") else "")))
        if d["one"]:
            out.append("s%s alone (swim_mean / swim_p95 / cam_px / static_frac): " % s + " | ".join(
                "%s %s / %s / %s / %s" % (n, f(o["swim_mean"]), f(o["swim_p95"]), f(o["cam_px"]), f(o["static_frac"])) for n, o in d["one"].items()))
        if "psnr" in d:
            q = d["psnr"]
            out.append("s%s first pass against the twin: PSNR %s dB (min %s), PCC %s (min %s), %s frames%s" % (
                s, f(q["psnr_mean"]), f(q["psnr_min"]), f(q["pcc_mean"]), f(q["pcc_min"]), f(q["frames"]), " (may be another picture)" if kind == "text" else ""))
        if d["files"]:
            out.append("s%s files: " % s + " ".join(d["files"].values()))
        if d["skipped"]:
            out.append("s%s left out: " % s + "; ".join(d["skipped"]))
    open(txt + ".tmp", "w").write("\n".join(out[:30]) + "\n"); os.replace(txt + ".tmp", txt)
    json.dump({"label": label, "kind": kind, "encode": "raw exports", "seeds": seeds}, open(js + ".tmp", "w"), indent=1); os.replace(js + ".tmp", js)
    print("\n".join(out[:30]))
EOF

man() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$MAN"; }
one() { # one <seed> <name> <clip>: the clip alone, the row kept beside the clip's own label
    local s=$1 name=$2 c=$3 b o
    b=$(basename "$c" .mp4); o=$P/reads/$(basename "$(dirname "$c")")/one-$b.jsonl
    mkdir -p "$(dirname "$o")/bgviz"
    fo "one-$b" "$o" "$PY" -I "$BG" --one "$c" --out @TMP@ --viz "$(dirname "$o")/bgviz" && man "$s" one "$name" "$o"
}

T0=$(date +%s)
for s in $SEEDS; do
    t0=$(date +%s)
    arm=$D/$L/$L-$K-n243-f$F-$E-s$s-$ARM.mp4
    tw=$D/$L/$L-$K-n243-f$F-$E-s$s-$TW.mp4
    complete "$arm" || { say "s$s skipped: the arm clip $(basename "$arm") is not complete by sha256"; man "$s" skip - "arm clip not complete: nothing made"; continue; }
    one "$s" arm "$arm"
    # the references of this seed: the own-job twin, R6, R4 (the twin is one of them except for label C)
    refs=()
    [ -n "$TWIS" ] && refs+=("twin=$TWIS:$tw") || refs+=("twin:$tw")
    [ "$TWIS" = R6 ] || refs+=("R6:$(r6 "$s")")
    [ "$TWIS" = R4 ] || refs+=("R4:$(r4 "$s")")
    for r in "${refs[@]}"; do
        n=${r%%:*}; c=${r#*:}
        complete "$c" || { say "s$s $n skipped: $(basename "$c") is not complete by sha256"; man "$s" skip - "$n not complete"; continue; }
        one "$s" "$n" "$c"
        echo "$L-s$s-$n $c $arm" > "$R/tmp/bg-s$s-$n.pairs"
        fo "bg-s$s-$n" "$R/bg-s$s-$n.jsonl" "$PY" -I "$BG" --pairs "$R/tmp/bg-s$s-$n.pairs" --out @TMP@ --viz "$R/bgviz" && man "$s" pair "$n" "$R/bg-s$s-$n.jsonl"
    done
    if complete "$tw"; then
        fo "psnr-s$s" "$R/psnr-s$s.json" "$PY" -I -c "$PYCODE" psnr @TMP@ "$tw" "$arm" && man "$s" psnr - "$R/psnr-s$s.json"
        fo "sheet-s$s" "$P/sheets/$L-s$s-sheet.png" "$PY" -I -c "$PYCODE" sheet @TMP@ "$L seed $s: $TWTXT (top), $ARMTXT (below)" "$TWTXT" "$tw" "$ARMTXT" "$arm" && man "$s" file sheet "$P/sheets/$L-s$s-sheet.png"
        if [ $KIND = firstlast ] && [ -s "$PIC" ]; then
            fo "crops-s$s" "$P/crops/$L-s$s-crops.png" "$PY" -I "$CROPS" @TMP@ "$WIN" 8,24,120 "start picture=$PIC" "dense=$tw" "arm=$arm" && man "$s" file crops "$P/crops/$L-s$s-crops.png"
        else
            fo "crops-s$s" "$P/crops/$L-s$s-crops.png" "$PY" -I "$CROPS" @TMP@ "$WIN" 8,24,120 "dense=$tw" "arm=$arm" && man "$s" file crops "$P/crops/$L-s$s-crops.png"
        fi
        printf '%s' "$TWTXT s$s" > "$R/tmp/l-s$s.txt"; printf '%s' "$ARMTXT s$s" > "$R/tmp/r-s$s.txt"
        dt="fontfile=$FONT:fontsize=34:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=20:y=20"
        fo "pair-s$s" "$P/pairs/$L-s$s-dense-left-arm-right.mp4" ffmpeg -hide_banner -loglevel error -y -threads 2 -i "$tw" -threads 2 -i "$arm" -filter_complex_threads 2 -filter_complex \
            "[0:v]drawtext=textfile=$R/tmp/l-s$s.txt:$dt[l];[1:v]drawtext=textfile=$R/tmp/r-s$s.txt:$dt[r];[l][r]hstack=inputs=2[v]" \
            -map "[v]" -map "0:a?" -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -threads 4 -c:a copy -movflags +faststart @TMP@ && man "$s" file pair "$P/pairs/$L-s$s-dense-left-arm-right.mp4"
        # The pair above carries the dense clip's sound only (-map 0:a), so it cannot be used to judge the arm's sound.
        # This second file is the same picture (stream copy, no re-encode) with the arm's sound. compose1882.py lists it.
        [ -s "$P/pairs/$L-s$s-dense-left-arm-right.mp4" ] && fo "pair-arm-sound-s$s" "$P/pairs/$L-s$s-dense-left-arm-right-arm-sound.mp4" ffmpeg -hide_banner -loglevel error -y \
            -i "$P/pairs/$L-s$s-dense-left-arm-right.mp4" -i "$arm" -map 0:v -map 1:a -c copy -movflags +faststart @TMP@
    else
        man "$s" skip - "no twin: no PSNR, sheet, crops, pair"
    fi
    say "s$s done in $(( $(date +%s) - t0 )) s"
done
"$CPU" "$PY" -I -c "$PYCODE" sum "$L" "$KIND" "$MAN" "$R/look.txt" "$R/look.json" < /dev/null || say "FAILED look.txt"
rm -f "$MAN"
say "all done in $(( $(date +%s) - T0 )) s: $R/look.txt"
