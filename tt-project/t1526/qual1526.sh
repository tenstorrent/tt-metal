#!/bin/bash
# Task 1526 (copy of t1488/qual1488.sh; changed: the root, the two text requests with their own seeds, the rows of
# RULE-port-add-1526.txt, a side-by-side clip of every seed; the start-picture requests ex4s and cams are gone), CPU
# only: the picture rows of /home/smarton/fasth3/private/flash/RULE-port-add-1526.txt for an arm (ON, or the spread arm
# DENSE2) against the base arm OFF from the same start noise, 15 s from text. The first pass; on the tracking shot
# (mos-*, seeds 44 42 43) lines 1, 2, 3 and 8 and, posted, the background row; on the still textured background (sc1s-*,
# seeds 43 44 45) lines 2 and 3 and the background row; and for looking (line 9), for EVERY seed, a labelled
# side-by-side clip (BASE left, ARM right), each clip's own frame-step video and a page of both; 2x crop sheets at seed 44.
#   qual1526.sh <ARM label> <BASE label> [n362|n243|n124]        e.g. qual1526.sh flashon-mo flashoff-mo
# Reads the clips of blx04 jobs under <root>/out/<label>/, <root> = /home/smarton/fasth3/data/t1526 (T1526_ROOT replaces
# it, for tests). Writes only <root>/post/<ARM>-vs-<BASE>/ and the table <root>/post/QUAL-<ARM>-vs-<BASE>.txt
# (n243, n124: ...-<BASE>-n243.txt). In the code SP is the ARM and DN the BASE (names kept from qual1488.sh).
# One fasth3-cpu process at a time. A rerun skips every output that is there; a case missing in either arm is skipped
# with a log line; a failed tool logs "FAILED <what>" and the script goes on (exit 1 at the end). Warm clips (w*) are
# never read. QUAL_ONLY=<case or shell pattern> keeps to the matching cases (a test). No VBench here: fasth3-score.
# An output of the BASE clip that another pair with the same BASE has made (<root>/post/*-vs-<BASE>/) is linked, not
# made again. Not here: the audio rows (audio1526.py), VBench, the gain line (gain1526.py).
# Launch: ttp detach --cores 4 qual1526 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1526/qual1526.sh flashon-mo flashoff-mo
set -u
[ $# -ge 2 ] || { echo "usage: qual1526.sh <ARM label> <BASE label> [n362|n243|n124]"; exit 2; }
SP=$1; DN=$2; N=${3:-n362}
case $N in n243|n124|n362) ;; *) echo "frames: n243, n124 or n362, not $N"; exit 2 ;; esac
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                # method.py wants a picture: its static figures (all line 1 reads) do not use it
SC=/home/smarton/fasth3/private/sharp-chili
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py                  # task 1432's file (same sha256 as its branch); its worktree is gone
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png: the picture argument of the raw export (not used by --arms raw)
ROOT=${T1526_ROOT:-/home/smarton/fasth3/data/t1526}
OUT=$ROOT/out
R=$ROOT/post/$SP-vs-$DN
TAB=$ROOT/post/QUAL-$SP-vs-$DN$([ "$N" = n362 ] || echo "-$N").txt
F=${QUAL_F:-f6}
ONLY=${QUAL_ONLY:-}
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
case $N in n124) TF=8,24,60,120 ;; n243) TF=8,24,60,120,180,235 ;; *) TF=8,24,60,120,180,235,300,355 ;; esac
[ -d "$OUT/$SP" ] && [ -d "$OUT/$DN" ] || { echo "no $OUT/$SP or no $OUT/$DN"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,fr,first,steps,method,cadence,bgkept,pulse,bg,bgviz,look,log,tmp/exp} "$(dirname "$TAB")" || exit 3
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
raw() {  # raw <clip name>: the one export line of every clip (measure1345.py export --arms raw) -> clips/<name>-raw.mp4
    local n=$1 t=$SECONDS
    [ -s "$R/clips/$n-raw.mp4" ] && return 0
    "$CPU" "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$R/tmp/exp/$n-raw.mp4" ] && mv "$R/tmp/exp/$n-raw.mp4" "$R/clips/$n-raw.mp4" && { log "ok export $n $((SECONDS - t))s"; return 0; }
    rm -f "$R/tmp/exp/$n-raw.mp4"; log "FAILED export $n"; fail=1; return 1
}
reuse() {  # reuse <path under $R>...: an output of the BASE clip another pair of the same BASE has made is linked here
    local o x
    for o in "$@"; do
        [ -s "$R/$o" ] && continue
        for x in "$ROOT"/post/*-vs-"$DN"/"$o"; do
            [ -s "$x" ] && [ ! "$x" -ef "$R/$o" ] && { ln "$x" "$R/$o" 2>/dev/null || cp "$x" "$R/$o"; } && { log "reused $o from ${x%/"$o"}"; break; }
        done
    done
}

# first pass of one pair (the only measure this script takes itself): noise sha256 of the two records, luma PSNR of the
# lossless frames, PCC of the denoised latent (.rows.npy), cosine of the sound (.audio.npy)
read -r -d '' FIRST <<'EOF'
import json, os, sys
import numpy as np
dn, sp = sys.argv[1:3]          # <out>/<label>/<label>-<case> of the BASE ("dense") and of the ARM ("sparse") clip
def rec(p):
    v = json.load(open(p + ".json"))
    return v[0] if isinstance(v, list) else v
def fr(p, ext):
    return os.path.join(os.path.dirname(p), "frames", os.path.basename(p) + ext)
rd, rp = rec(dn), rec(sp)
nd, ns = rd.get("noise_sha256"), rp.get("noise_sha256")
out = {"noise_dense": nd, "noise_sparse": ns, "noise_equal": bool(nd) and nd == ns and all(nd.values()) if isinstance(nd, dict) else bool(nd) and nd == ns}
for k, r in (("dense", rd), ("sparse", rp)):
    out[k] = {x: r.get(x) for x in ("job", "tree", "sol_schedule", "vsa_sparsity", "dynamic_length", "forwards", "call_s", "noise_error", "bucket", "buckets_seen", "extra_rungs")}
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

log "qual start: arm $SP against base $DN, $N $F${ONLY:+, only $ONLY}"
for req in mos-$N-$F-t sc1s-$N-$F-t; do
case $req in sc1s-*) SEEDS="43 44 45" ;; *) SEEDS="44 42 43" ;; esac
# a request neither label holds a timed clip of (sc1 under the tracking shot's labels) is passed over without a line
compgen -G "$OUT/$SP/$SP-${req%%-*}-*.json" > /dev/null || compgen -G "$OUT/$DN/$DN-${req%%-*}-*.json" > /dev/null || continue
for s in $SEEDS; do
    k=$req-s$s; d=$DN-$k; p=$SP-$k
    # shellcheck disable=SC2254
    [ -z "$ONLY" ] || case $k in $ONLY) ;; *) continue ;; esac
    miss=
    for x in "$DN/$d.json" "$DN/frames/$d.yuv" "$SP/$p.json" "$SP/frames/$p.yuv"; do [ -s "$OUT/$x" ] || miss="$miss $x"; done
    [ -z "$miss" ] || { log "skip $k: missing$miss"; continue; }
    # frames and sound under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
    for a in "$DN" "$SP"; do ln -sf "$OUT/$a/frames/$a-$k.yuv" "$R/fr/$a-$k.yuv"; ln -sf "$OUT/$a/frames/$a-$k.audio.npy" "$R/fr/$a-$k.aud.npy"; done
    so first "$R/first/$k.json" "$CPU" "$PY" -I -c "$FIRST" "$OUT/$DN/$d" "$OUT/$SP/$p"
    reuse "steps/$d.json" "clips/$d-raw.mp4" "pulse/$d.jsonl" "cadence/$d-raw.txt" "method/$d-raw.json" "bgkept/$d-raw.json" "look/$d-diff.mp4"
    # frame steps (line 8's hitch; no start or last picture in a text request); BASE against itself, ARM against BASE
    fo steps "$R/steps/$d.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" - -
    fo steps "$R/steps/$p.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" - -
    raw "$d" && raw "$p" || continue
    cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
    for n in "$d" "$p"; do
        c=$R/clips/$n-raw.mp4
        echo "$n|HyperFlow Flash ${n%%-*} $F|${F#f}|$c" > "$R/tmp/pulse.$n.list"
        fo pulse "$R/pulse/$n.jsonl" "$CPU" "$PY" -I "$PULSE" read @TMP@ "$R/tmp/pulse.$n.list"
        so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
        case $req in
            mos-*)
                fo method "$R/method/$n-raw.json" "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
                so bgkept "$R/bgkept/$n-raw.json" "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" ;;
        esac
    done
    echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
    fo bg "$R/bg/$k.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
    # for looking (line 9), every seed: BASE left, ARM right; each clip's own frame-step video (x8); both on one page
    for n in "$d" "$p"; do
        fo diff "$R/look/$n-diff.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$R/clips/$n-raw.mp4" -vf "$DIFF" $X264 -an @TMP@
    done
    txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
    sbs=$R/look/$k-$DN-left-$SP-right.mp4
    fo sbs "$sbs" "$CPU" ffmpeg -v error -y -threads 4 -i "$cd" -i "$cp" -filter_complex \
        "[0:v]drawtext=text='$DN s$s':$txt[a];[1:v]drawtext=text='$SP s$s':$txt[b];[a][b]hstack=inputs=2" $X264 -an @TMP@
    [ -s "$R/look/$d-diff.mp4" ] && [ -s "$R/look/$p-diff.mp4" ] && [ -s "$sbs" ] && \
        fo page "$R/look/$k-page.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$sbs" -i "$R/look/$d-diff.mp4" \
            -i "$R/look/$p-diff.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
    if [ "$s" = 44 ]; then   # the crops: seed 44 of each request
        for w in centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160; do
            fo crops "$R/look/$k-${w%%:*}.png" "$CPU" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" "$TF" "$DN=$cd" "$SP=$cp"
        done
    fi
    log "measured $k"
done
done

# the rows table: one row per rule line and request; cells are arm/base
"$CPU" "$PY" -I - "$R" "$SP" "$DN" "$N" "$F" > "$R/tmp/QUAL.txt" 2>> "$R/log/table.err" <<'EOF' && mv "$R/tmp/QUAL.txt" "$TAB" || { log "FAILED table"; fail=1; }
import glob, json, os, re, sys, time
R, SP, DN, N, F = sys.argv[1:6]
SEEDS = ("44", "42", "43")   # set per request below: the tracking shot 44 42 43, sc1 43 44 45
BUCKET = {"flashon": 109568, "flashoff": 111616, "flashld": 110592}   # VALID ARM, by the label's first word
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()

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
def clip(label, k):
    """the measures of one clip from the tools' own outputs"""
    n = f"{label}-{k}"
    if n in CACHE:
        return CACHE[n]
    r = {}
    m = jload(f"{R}/method/{n}-raw.json") or {}
    r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
    r["still"] = m.get("static_still") if m.get("static_still") == m.get("static_still") else None   # nan: no still pixel
    pu = jlines(f"{R}/pulse/{n}.jsonl")
    if pu:
        r["pulse"] = (pu[-1].get("still") or {}).get("amp")
        r["pulse_why"] = None if pu[-1].get("still") else "pulse1432: under 2000 still pixels in this clip"
        r["pulse_box"], r["pulse_sign"] = (pu[-1].get("fur") or {}).get("amp"), (pu[-1].get("sign") or {}).get("amp")
    h = re.search(r"held (\d+)%", text(f"{R}/cadence/{n}-raw.txt"))
    if h:
        r["held"] = float(h.group(1))
    b = jlines(f"{R}/bgkept/{n}-raw.json")
    if b:
        r["kept_min"] = b[-1].get("kept_min")
    s = jload(f"{R}/steps/{n}.json") or {}
    for key in ("max_over_median", "pcc_vs_S", "psnr_vs_S_mean"):
        r[key] = s.get(key)
    CACHE[n] = r
    return r

FIRSTP = {os.path.basename(p)[:-5]: jload(p) for p in glob.glob(f"{R}/first/*.json")}
WHY = {"text": "no method.py output", "leaves": "no method.py output", "still": "no method.py output, or no still pixel", "pulse": "no pulse1432.py output",
       "held": "no cadence.py output", "kept_min": "no bgkept.py output", "max_over_median": "no steps1429.py output"}

def val(req, key):
    def g(s):
        k = f"{req}-s{s}"
        fp = FIRSTP.get(k)
        if not fp:
            return "pair not measured"
        if not fp.get("noise_equal"):
            return "start noise differs: the pair is not a row"
        a, d = clip(SP, k), clip(DN, k)
        if a.get(key) is None or d.get(key) is None:
            return a.get(key + "_why") or d.get(key + "_why") or WHY.get(key, "no tool output: see FAILED in the log")
        return a[key], d[key]
    return g

def ok(kind, x, p, d):
    """ratio: p <= x * d; le: p <= d; gt / ge: p not lower than d by x or more / by more than x; abs: within x;
    ratio_lo: the sheet's static share rule (p >= 0.7 x d where d >= 0.15)"""
    if kind == "ratio":
        return p <= x * d + 1e-9
    if kind == "le":
        return p <= d + 1e-9
    if kind == "ratio_lo":
        return d < 0.15 or p >= 0.7 * d
    df = round(p - d, 6)
    return df > -x if kind == "gt" else df >= -x if kind == "ge" else abs(df) <= x

def line(name, cells, mean, thr, verdict, why=None):
    print(f"{name:<42}" + "".join(f"{c:>17}" for c in cells) + f"{mean:>17}  {thr:<40} {verdict}" + (f"   [n/a: {why}]" if why else ""))

def emit(name, get, nd, kind=None, x=None, how="mean", thr="posted, no threshold"):
    """a row of arm/base cells; how: 'mean' = judged on the three-seed mean (a seed that misses alone gets a *),
    'seed' = every seed must hold, 'both' = every seed and the mean"""
    cells, ps, ds, bad, why = [], [], [], [], None
    for s in SEEDS:
        v = get(s)
        if isinstance(v, str):
            cells.append("n/a"); why = why or f"s{s}: {v}"
            continue
        p, d = v
        miss = bool(kind) and not ok(kind, x, p, d)
        ps.append(p); ds.append(d); bad += [s] if miss else []
        cells.append(f"{p:.{nd}f}/{d:.{nd}f}" + ("*" if miss else ""))
    if not ps:
        return line(name, cells, "n/a", thr, "n/a" if kind else "-", why)
    mp, md = sum(ps) / len(ps), sum(ds) / len(ds)
    verdict = "-"
    if kind:
        good = (how == "seed" or ok(kind, x, mp, md)) and (how == "mean" or not bad)
        verdict = ("HOLD" if good else "MISS") + (f" ({len(ps)} of 3 seeds)" if len(ps) < 3 else "")
    line(name, cells, f"{mp:.{nd}f}/{md:.{nd}f}", thr, verdict, why)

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
    eq = [(FIRSTP.get(f"{req}-s{s}") or {}).get("noise_equal") for s in SEEDS]
    line("first pass: start noise sha256", ["n/a" if e is None else "equal" if e else "DIFFERS" for e in eq], "", "equal, else the pair is no row",
         "n/a" if all(e is None for e in eq) else "MISS" if any(e is False for e in eq) else "HOLD" + ("" if all(eq) else f" ({sum(1 for e in eq if e)} of 3 seeds)"))
    bk = [((FIRSTP.get(f"{req}-s{s}") or {}).get("sparse", {}).get("bucket"), (FIRSTP.get(f"{req}-s{s}") or {}).get("dense", {}).get("bucket")) for s in SEEDS]
    want = (BUCKET.get(SP.split("-")[0]), BUCKET.get(DN.split("-")[0]))
    line("valid arm: bucket (padded length)", ["n/a" if None in b else f"{b[0]}/{b[1]}" + ("" if None in want or b == want else "*") for b in bk], "",
         f"{want[0]}/{want[1]} (by the labels)" if None not in want else "labels not flashon / flashoff / flashld",
         "n/a" if None in want or all(None in b for b in bk) else "HOLD" if all(b == want for b in bk) else "MISS" if any(None not in b and b != want for b in bk) else f"HOLD ({sum(1 for b in bk if b == want)} of 3 seeds)",
         None if all(None not in b for b in bk) else "no bucket in a clip's json: GAIN.txt / DENSE.txt read the job log")
    one("first pass: luma PSNR dB (min)", "psnr_mean", 2, lambda fp: f" ({fp.get('psnr_min'):.1f})")
    one("first pass: PCC denoised latent", "pcc_latent", 4)
    emit("first pass: PCC frames (steps1429)", lambda s: (lambda v: v if isinstance(v, str) else (v[0], 1.0))(val(req, "pcc_vs_S")(s)), 4, thr="posted (arm / base against itself)")
    one("first pass: audio cosine", "audio_cos", 4)

def pulse(req):
    emit("2 PULSE still amp (pulse1432)", val(req, "pulse"), 4, "le", None, thr="mean not higher than base's")
    emit("2 beside: amp, window 100,330,320x240", val(req, "pulse_box"), 4, thr="posted: a fixed window, moving picture")
    emit("2 beside: amp, window 1150,300,192", val(req, "pulse_sign"), 4, thr="posted: a fixed window, moving picture")

def flicker(req):
    emit("1 FLICKER static_text window (method)", val(req, "text"), 3, "ratio", 1.03, thr="mean <= 1.03 x base")
    emit("1 FLICKER static_leaves window (method)", val(req, "leaves"), 3, "ratio", 1.03, thr="mean <= 1.03 x base")
    emit("1 beside: static_still (method)", val(req, "still"), 3, thr="posted: all still pixels")

def held(req):
    emit("3 HELD FRAMES % (cadence)", val(req, "held"), 1, "le", None, thr="mean not higher than base's")

def background(req, judged):
    """RULE-port-add-1526.txt: ratio_own of ARM over BASE on the seeds whose pair bgstab.py calls valid; a seed is outside
    the sheet's rule (*) when ratio_own - 1 is over 0.3 or the arm's static share is under 0.7 of the base's (base's 0.15 or
    more). judged (sc1): mean of the valid seeds <= 1.10 and no seed outside; under two valid seeds the row is UNREAD.
    Not judged (the tracking shot): posted."""
    rows = {s: (jlines(f"{R}/bg/{req}-s{s}.jsonl") or [None])[-1] for s in SEEDS}
    cells, flags, vals, outside, why, cams = [], [], [], [], None, []
    for s, r in rows.items():
        fp = FIRSTP.get(f"{req}-s{s}")
        if not r or not r.get("valid") or r.get("ratio_own") is None or not (fp or {}).get("noise_equal"):
            cells.append("n/a"); flags.append("no pair" if not fp or not fp.get("noise_equal") or not r else "invalid" if not r.get("valid") else "no own mask")
            why = why or f"s{s}: " + ("pair not measured" if not fp else "start noise differs: the pair is not a row" if not fp.get("noise_equal") else "no bgstab.py output" if not r
                                     else "bgstab: " + r.get("why", "no textured static background in a mask"))
            continue
        d, a = r["dense"], r["arm"]
        cd, ca = d.get("cam_px", 0), a.get("own", {}).get("cam_px", a.get("cam_px", 0))
        if not (min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * max(min(cd, ca), 1e-6)):
            cams.append(f"s{s} camera {ca:.2f}/{cd:.2f} px a frame")
        out = r["ratio_own"] - 1 > 0.3 or (d["static_frac"] >= 0.15 and a["static_frac"] < 0.7 * d["static_frac"])
        vals.append(r["ratio_own"]); outside += [s] if out else []; flags.append("valid, OUTSIDE" if out else "valid")
        cells.append(f"{r['ratio_own']:.3f}" + ("*" if out else ""))
    thr = "valid-seed mean <= 1.10, none outside" if judged else "posted here, decides nothing"
    m = sum(vals) / len(vals) if vals else None
    if not judged:
        verdict = "-"
    elif len(vals) < 2:
        verdict = f"UNREAD ({len(vals)} of 3 seeds valid)"
    else:
        verdict = ("HOLD" if m <= 1.10 and not outside else "MISS") + (f" ({len(vals)} of 3 seeds)" if len(vals) < 3 else "")
    line("BACKGROUND ratio_own (bgstab)", cells, f"{m:.3f}" if vals else "n/a", thr, verdict, why)
    line("  bgstab valid flag / outside the rule", flags, "", "outside: ratio-1 > 0.3 or share < 0.7x", (f"{len(outside)} seed(s) outside" if outside else "none outside") if vals else "n/a")
    if cams:
        print("  note: " + "; ".join(cams) + ": under 0.5 or over 3x apart (task 1525's sheet would not count the pair; this rule reads the tool's flag)")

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
    emit("  static_frac", sub("static_frac", False), 3, "ratio_lo", None, how="seed", thr="each seed >= 0.7 x base (base >= 0.15)")

def info(arm):
    for fp in FIRSTP.values():
        if fp and fp.get(arm):
            i = fp[arm]
            return f"job {i.get('job')}, tree {str(i.get('tree'))[:12]}, bucket {i.get('bucket')}, extra_rungs {i.get('extra_rungs')}, dynamic_length {i.get('dynamic_length')}, forwards {i.get('forwards')}"
    return "no record read"

print(f"QUAL rows, task 1526: arm {SP} against base {DN} from the same start noise, 15 s from text, {N} {F}. Written {time.strftime('%Y-%m-%d %H:%M %Z')} by tt-project/t1526/qual1526.sh.")
print(f"arm  {SP}: {info('sparse')}\nbase {DN}: {info('dense')}")
print("Rule: /home/smarton/fasth3/private/flash/RULE-port-add-1526.txt (PICTURE LINES: ON against OFF, three-seed means; the first label is the arm, the second OFF).")
if SP.startswith("flashld"):
    print("This arm is DENSE2, the spread arm: its HOLD/MISS words decide nothing. The rule's tolerated miss of a line is |mean base - mean arm| of that row here.")
print("Cells are arm/base. '*' = that seed alone is outside the line (lines judged on the three-seed mean still read the mean).")
print("n/a = not computed, the reason at the end of its row ('pair not measured' = the case is missing in an arm or its first pass failed: the log).")
print("First-pass rows decide nothing. Line 1 on a text clip: method.py's two fixed windows (1150,300,192 and 0,270,192 of 1344x768) hold moving picture")
print("on a tracking shot, so the row is the size of the frame steps there, not shimmer on still pixels; static_still (all still pixels) stands beside it.")
print(f"Tool outputs and log: {R}/ (log/qual.log)\n")
REQS = [(f"mos-{N}-{F}-t", "TRACKING SHOT from text (prompt key mo): lines 1, 2, 3, 8; the background row posted", ("44", "42", "43")),
        (f"sc1s-{N}-{F}-t", "STILL TEXTURED BACKGROUND from text (prompt key sc1): lines 2, 3 and the background row", ("43", "44", "45"))]
run = text(f"{R}/log/qual.log").rsplit(" qual start: ", 1)[-1].splitlines()[1:]   # this run's lines only
SHOWN = []
for req, title, SEEDS in REQS:
    if not any(k.startswith(req + "-s") for k in FIRSTP):
        if any(f" skip {req}-s" in x for x in run):   # else: neither label holds this request
            print(f"== {title}: {req}-s{'/'.join(SEEDS)}\nno pair measured: the case is missing in an arm (log: 'skip')\n")
        continue
    SHOWN.append((req, SEEDS))
    print(f"== {title}: {req}-s{'/'.join(SEEDS)}")
    line("row (tool)", [f"seed {s}" for s in SEEDS], "3-seed mean", "threshold", "HOLD/MISS")
    firstpass(req)
    if req.startswith("mos"):
        flicker(req)
        pulse(req)
        held(req)
        emit("8 PAN hitch: max step / median", val(req, "max_over_median"), 3, "ratio", 1.25, how="both", thr="each seed and the mean <= 1.25 x base")
        emit("8 PAN background kept_min (bgkept)", val(req, "kept_min"), 3, "ge", 0.02, thr="mean not lower than base by over 0.02")
        background(req, False)
    else:
        pulse(req)
        held(req)
        emit("beside: max step / median (steps1429)", val(req, "max_over_median"), 3)
        background(req, True)
    print("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the side-by-side pair of every seed and each clip's own frame-step video, named at the end; no number]")
    print()
print("Not in this table: the audio rows (audio1526.py: AUDIO.txt), VBench (fasth3-score only), the gain line (GAIN.txt), the byte checks (BYTES.txt).")
fails = [x.strip() for x in run if " FAILED " in x or " skip " in x]
if fails:
    print("skipped or failed in the log (last 12):\n  " + "\n  ".join(fails[-12:]))
print(f"\nFor looking (line 9), every seed: the pair ({DN} left, {SP} right), the page (the pair over each clip's own frame steps x8), the frame-step videos; seed 44: 2x crop sheets (rows {DN} / {SP}):")
for req, seeds in SHOWN:
    for s in seeds:
        k = f"{req}-s{s}"
        got = [p for p in [f"{R}/look/{k}-{DN}-left-{SP}-right.mp4", f"{R}/look/{k}-page.mp4", f"{R}/look/{DN}-{k}-diff.mp4", f"{R}/look/{SP}-{k}-diff.mp4"]
               + sorted(glob.glob(f"{R}/look/{k}-*.png")) + sorted(glob.glob(f"{R}/bgviz/{k}.*.jpg")) if os.path.exists(p)]
        print("\n".join(got) if got else f"{k}: nothing written")
EOF
[ -s "$TAB" ] && log "table: $TAB"
log "qual done: $SP against $DN, fail=$fail"
exit $fail
