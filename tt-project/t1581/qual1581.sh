#!/bin/bash
# Task 1581 (a copy of t1474/qual1474.sh; changed: the paths, the one request, bgstab on it, the rule's per-seed reading,
# a pair video of every seed, ffmpeg's thread counts, the last line). CPU only: the picture rows of
# /home/smarton/fasth3/private/flash/RULE-add-1581.txt for the Sol arm (tau 1.25) against the dense arm D from the same
# start noise, on the stream request ex4s-n243-f6-e (hedgehog ex4, start + last picture, 243 frames, 768x1344, 6
# forwards), seeds 44, 42, 43: the first pass, lines 1-7 of RULE.txt with D in the place of "served", the background line
# (bgstab.py ratio_own, three-seed mean at most 1.100) and the per-seed reading of the stop rule. For looking (line 9),
# every seed: the pair video (dense left, arm right, each side's difference video under it, 1280 px wide), the
# full-size difference video of each arm and 2x crop sheets. Line 8 does not apply (no tracking shot is rendered).
#   qual1581.sh <SPARSE label> <DENSE label> [n243]        e.g. qual1581.sh flashsol125 flashq256_10
# Reads the clips of blx04 jobs under /home/smarton/fasth3/data/t1581/out/<label>/ (nothing is written there). Writes
# only /home/smarton/fasth3/data/t1581/post/<SPARSE>-vs-<DENSE>/ and, in /home/smarton/fasth3/private/flash/sol-tau125/,
# the table QUAL-<SPARSE>-vs-<DENSE>.txt and the pairs pair-ex4s-n243-f6-e-s<seed>.mp4 (a copy of look/<case>-pair.mp4:
# the last pair of labels run owns these names; the labels are drawn in the picture).
# One fasth3-cpu process at a time, 4 threads. A rerun skips every output that is there; a seed missing in either arm is
# skipped with a log line and counts as a failure; a failed tool logs "FAILED <what>" and the script goes on (exit 1 at
# the end). The last line is "QUAL1581 DONE" when all three seeds are measured and nothing failed, else "QUAL1581 NOT
# DONE". Warm clips (w*) are never read. QUAL_ONLY=<case or shell pattern> keeps to the matching cases (a test). No
# VBench here: fasth3-score.
# Launch, from tt-metal: tt-project/harness/bin/fasth3-cpu bash tt-project/t1581/qual1581.sh flashsol125 flashq256_10
set -u
[ $# -ge 2 ] || { echo "usage: qual1581.sh <SPARSE label> <DENSE label> [n243]"; exit 2; }
SP=$1; DN=$2; N=${3:-n243}
case $N in n243) ;; *) echo "frames: n243 only, not $N"; exit 2 ;; esac
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                # the start picture the chat-run scripts were run with
SC=/home/smarton/fasth3/private/sharp-chili
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py                  # task 1432's file (same sha256 as its branch); its worktree is gone
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png, ex4-last.png: the pictures the jobs were given
OUT=/home/smarton/fasth3/data/t1581/out
R=/home/smarton/fasth3/data/t1581/post/$SP-vs-$DN
PUB=/home/smarton/fasth3/private/flash/sol-tau125    # the table and the pair videos
TAB=$PUB/QUAL-$SP-vs-$DN.txt
F=${QUAL_F:-f6}
ONLY=${QUAL_ONLY:-}
BOX=100,330,320,240
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
# ffmpeg run by this script itself: the main thread decodes and filters, x264 has 2 threads and its lookahead thread
FF="ffmpeg -v error -y -filter_threads 1 -filter_complex_threads 1"
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -threads 2 -r 24"
[ -d "$OUT/$SP" ] && [ -d "$OUT/$DN" ] || { echo "no $OUT/$SP or no $OUT/$DN"; echo "QUAL1581 NOT DONE"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,fr,first,steps,method,cadence,pf-fur,bands,dark,pulse,crisp,bg,bgviz,look,log,tmp/exp} "$PUB" || exit 3
fail=0; seen=0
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

# first pass of one pair (the only measure this script takes itself): noise sha256 of the two records, luma PSNR of the
# lossless frames, PCC of the denoised latent (.rows.npy), cosine of the sound (.audio.npy)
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

log "qual start: sparse $SP against dense $DN, $N $F${ONLY:+, only $ONLY}"
for req in ex4s-$N-$F-e; do      # the one request of RULE-add-1581.txt (no text request, no first-keyframe request)
for s in 44 42 43; do
    k=$req-s$s; d=$DN-$k; p=$SP-$k
    # shellcheck disable=SC2254
    [ -z "$ONLY" ] || case $k in $ONLY) ;; *) continue ;; esac
    miss=
    for x in "$DN/$d.json" "$DN/frames/$d.yuv" "$SP/$p.json" "$SP/frames/$p.yuv"; do [ -s "$OUT/$x" ] || miss="$miss $x"; done
    [ -z "$miss" ] || { log "skip $k: missing$miss"; fail=1; continue; }
    # frames and sound under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
    for a in "$DN" "$SP"; do ln -sf "$OUT/$a/frames/$a-$k.yuv" "$R/fr/$a-$k.yuv"; ln -sf "$OUT/$a/frames/$a-$k.audio.npy" "$R/fr/$a-$k.aud.npy"; done
    so first "$R/first/$k.json" "$CPU" "$PY" -I -c "$FIRST" "$OUT/$DN/$d" "$OUT/$SP/$p"
    # frame steps, frame 0 and the last frame against the pictures (line 7); D against itself, sparse against D
    first=$FR/ex4-first.png; last=$FR/ex4-last.png
    fo steps "$R/steps/$d.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" "$first" "$last"
    fo steps "$R/steps/$p.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" "$first" "$last"
    raw "$d" && raw "$p" || continue
    cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
    for n in "$d" "$p"; do
        c=$R/clips/$n-raw.mp4
        echo "$n|HyperFlow Flash ${n%%-*} $F|${F#f}|$c" > "$R/tmp/pulse.$n.list"
        fo pulse "$R/pulse/$n.jsonl" "$CPU" "$PY" -I "$PULSE" read @TMP@ "$R/tmp/pulse.$n.list"
        fo method "$R/method/$n-raw.json" "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
        so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
        so pf-fur "$R/pf-fur/$n-raw.txt" env BOX=$BOX MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
        so bands "$R/bands/$n-raw.txt" env MARGIN=16 "$CPU" "$PY" -I "$CHAT/bands.py" "$PIC" "$c"
        so dark "$R/dark/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
    done
    fo crisp "$R/crisp/$k.jsonl" "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" @TMP@ "D=$cd" "P=$cp"
    # the background line: bgstab.py on the pair of this request too (in qual1474.sh: on the text requests only)
    echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
    fo bg "$R/bg/$k.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
    # for looking, every seed: each arm's difference video (frame minus previous, absolute, x8), full size; the pair
    # (dense left, arm right, 640 px each, labelled, each side's difference video under its colour video); the crops
    for n in "$d" "$p"; do
        fo diff "$R/look/$n-diff.mp4" "$CPU" $FF -threads 1 -i "$R/clips/$n-raw.mp4" -vf "$DIFF" $X264 -an @TMP@
    done
    txt="fontfile=$FONT:x=10:y=10:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=5"
    [ -s "$R/look/$d-diff.mp4" ] && [ -s "$R/look/$p-diff.mp4" ] && \
        fo pair "$R/look/$k-pair.mp4" "$CPU" $FF -threads 1 -i "$cd" -threads 1 -i "$cp" -threads 1 -i "$R/look/$d-diff.mp4" -threads 1 -i "$R/look/$p-diff.mp4" -filter_complex \
            "[0:v]scale=640:-2,drawtext=text='dense $DN s$s':$txt[a];[1:v]scale=640:-2,drawtext=text='arm $SP s$s':$txt[b];[2:v]scale=640:-2,drawtext=text='dense difference x8':$txt[c];[3:v]scale=640:-2,drawtext=text='arm difference x8':$txt[e];[a][b]hstack=inputs=2[x];[c][e]hstack=inputs=2[y];[x][y]vstack=inputs=2" $X264 -an @TMP@
    if [ -s "$R/look/$k-pair.mp4" ] && ! cmp -s "$R/look/$k-pair.mp4" "$PUB/pair-$k.mp4"; then
        cp "$R/look/$k-pair.mp4" "$PUB/pair-$k.mp4.tmp" && mv "$PUB/pair-$k.mp4.tmp" "$PUB/pair-$k.mp4" && log "ok pair copied to $PUB/pair-$k.mp4" || { log "FAILED copy of pair-$k.mp4"; fail=1; }
    fi
    for w in quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110; do
        fo crops "$R/look/$k-${w%%:*}.png" "$CPU" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" 8,24,120 "start picture=$FR/ex4-first.png" "dense=$cd" "sparse=$cp"
    done
    seen=$((seen + 1))
    log "measured $k"
done
done

# the rows table: one row per rule line and request; cells are sparse/dense
"$CPU" "$PY" -I - "$R" "$SP" "$DN" "$N" "$F" "$PUB" > "$R/tmp/QUAL.txt" 2>> "$R/log/table.err" <<'EOF' && mv "$R/tmp/QUAL.txt" "$TAB" || { log "FAILED table"; fail=1; }
import glob, json, os, re, sys, time
R, SP, DN, N, F, PUB = sys.argv[1:7]
SEEDS = ("44", "42", "43")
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
       "max_over_median": "no steps1429.py output", "psnr_first_vs_start_picture": "no start picture in this request",
       "psnr_last_vs_last_picture": "no last picture in this request"}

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
    """a row of sparse/dense cells; how: 'mean' = judged on the three-seed mean (a seed that misses alone gets a *),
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
    one("first pass: luma PSNR dB (min)", "psnr_mean", 2, lambda fp: f" ({fp.get('psnr_min'):.1f})")
    one("first pass: PCC denoised latent", "pcc_latent", 4)
    emit("first pass: PCC frames (steps1429)", lambda s: (lambda v: v if isinstance(v, str) else (v[0], 1.0))(val(req, "pcc_vs_S")(s)), 4, thr="posted (sparse / D against itself)")
    one("first pass: audio cosine", "audio_cos", 4)

def pulse(req):
    emit("2 PULSE still amp (pulse1432)", val(req, "pulse"), 4, "le", None, thr="mean not higher than D's")

def hedgehog(req, last):
    emit("1 FLICKER static_text (method)", val(req, "text"), 3, "ratio", 1.03, thr="mean <= 1.03 x D")
    emit("1 FLICKER static_leaves (method)", val(req, "leaves"), 3, "ratio", 1.03, thr="mean <= 1.03 x D")
    pulse(req)
    emit("3 HELD FRAMES % (cadence)", val(req, "held"), 1, "le", None, thr="mean not higher than D's")
    for f in (8, 24, 120):
        emit(f"4 FUR DETAIL frame {f} (perframe)", val(req, f"fur{f}"), 2, "gt", 0.10, thr="mean not lower than D by 0.10 or more")
    for nm, lab in (("hair", "hair scale (bands finest)"), ("edge", "edge scale (bands mid)")):
        for f in (8, 24, 120):
            emit(f"4 beside: {lab} f{f}", val(req, f"{nm}{f}"), 2, thr="posted: whole frame, 1.00 = start picture")
    emit("5 THIN LINES eyes (crisp c, all)", val(req, "crisp_eyes"), 3, "gt", 0.10, how="seed", thr="each seed not lower than D by 0.10+")
    emit("5 beside: quill (crisp c, all)", val(req, "crisp_quill"), 3)
    emit("5 beside: head (crisp c, all)", val(req, "crisp_head"), 3)
    for f in (0, 8, 24, 120):
        emit(f"6 LUMA mean Y frame {f} (dark)", val(req, f"Y{f}"), 1, "abs", 1.0, thr="mean within 1.0 grey level of D")
    emit("7 LAST FRAME vs last picture dB", val(req, "psnr_last_vs_last_picture"), 2, "ge", 1.0, thr="mean not over 1.0 dB under D")
    emit("7 frame 0 vs start picture dB", val(req, "psnr_first_vs_start_picture"), 2, "ge", 1.0, thr="mean not over 1.0 dB under D")
    bg = background(req)
    print("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the pairs, difference videos and crops named at the end; no number]")
    perseed(req, bg)

def background(req):
    """RULE-add-1581.txt: ratio_own of the arm over D, three-seed mean at most 1.100 (three decimals); a seed misses
    when its ratio_own is over 1.100 (its *). Returns per seed: True = missed, False = held, None = not read.
    (qual1474.sh's rule of the moving-camera text requests, camera px and D's seed spread, is not in this rule.)"""
    rows = {s: (jlines(f"{R}/bg/{req}-s{s}.jsonl") or [None])[-1] for s in SEEDS}
    cells, vals, missed, why = [], [], {}, None
    for s, r in rows.items():
        fp = FIRSTP.get(f"{req}-s{s}")
        if not r or not r.get("valid") or r.get("ratio_own") is None or not (fp or {}).get("noise_equal"):
            cells.append("n/a"); missed[s] = None
            why = why or f"s{s}: " + ("pair not measured" if not fp else "start noise differs: the pair is not a row" if not fp.get("noise_equal") else "no bgstab.py output" if not r
                                     else "bgstab: " + r.get("why", "no textured static background in a mask"))
            continue
        missed[s] = r["ratio_own"] > 1.100 + 1e-9
        vals.append(r["ratio_own"])
        cells.append(f"{r['ratio_own']:.3f}" + ("*" if missed[s] else ""))
    if vals:
        m = round(sum(vals) / len(vals), 3)
        verdict = ("HOLD" if m <= 1.100 else "MISS") + (f" ({len(vals)} of 3 seeds)" if len(vals) < 3 else "")
    line("BACKGROUND ratio_own (bgstab)", cells, f"{m:.3f}" if vals else "n/a", "mean <= 1.100; seed misses (*) > 1.100", verdict if vals else "n/a", why)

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
    emit("  static_frac", sub("static_frac", False), 3)
    return missed

def perseed(req, bg):
    """RULE-add-1581.txt, PER-SEED READING FOR THE STOP RULE: a seed misses the flicker line when its static_text or its
    static_leaves is more than 1.03 x D's value of the same seed, the background line when its ratio_own is over 1.100"""
    fl = {}
    for s in SEEDS:
        v = [val(req, key)(s) for key in ("text", "leaves")]
        fl[s] = None if any(isinstance(x, str) for x in v) else any(not ok("ratio", 1.03, a, d) for a, d in v)
    print("\nPER-SEED READING for the stop rule (RULE-add-1581.txt): is the line missed on that seed?")
    stop = []
    for name, m, thr in (("FLICKER line missed on the seed", fl, "text or leaves > 1.03 x D, same seed"), ("BACKGROUND line missed on the seed", bg, "ratio_own > 1.100")):
        n, read = sum(1 for s in SEEDS if m[s]), sum(1 for s in SEEDS if m[s] is not None)
        stop.append(True if n >= 2 else False if read - n >= 2 else None)   # None: too few seeds read to say
        line(name, ["n/a" if m[s] is None else "yes" if m[s] else "no" for s in SEEDS], f"{n} of {read} seeds", thr,
             "2 or 3 seeds: STOP" if stop[-1] else "under 2 seeds" if stop[-1] is False else "n/a", None if read == 3 else f"{3 - read} of 3 seeds not read: see the rows above")
    print("STOP RULE (either line missed on 2 or 3 of the seeds: the rows and pairs are reported, no second job, no further Sol job on Flash): "
          + ("MET" if any(x is True for x in stop) else "not met" if all(x is False for x in stop) else "n/a (a seed is not read)"))

def info(arm):
    for fp in FIRSTP.values():
        if fp and fp.get(arm):
            i = fp[arm]
            return f"job {i.get('job')}, tree {str(i.get('tree'))[:12]}, sol_schedule {i.get('sol_schedule')}, vsa {i.get('vsa_sparsity')}, dynamic_length {i.get('dynamic_length')}, forwards {i.get('forwards')}"
    return "no record read"

print(f"QUAL rows, task 1581: sparse {SP} against dense {DN} from the same start noise, {N} {F}. Written {time.strftime('%Y-%m-%d %H:%M %Z')} by tt-project/t1581/qual1581.sh.")
print(f"sparse {SP}: {info('sparse')}\ndense  {DN}: {info('dense')}")
print("Rule: /home/smarton/fasth3/private/flash/RULE-add-1581.txt (picture lines: lines 1-7 and 9 of RULE.txt with D in the place of 'served'; the background line; the per-seed reading).")
print("Cells are sparse/dense. '*' = that seed alone is outside the line (lines judged on the three-seed mean still read the mean).")
print("n/a = not computed, the reason at the end of its row ('pair not measured' = the case is missing in an arm or its first pass failed: the log).")
print("First-pass rows decide nothing. The crops and the pairs with their difference videos are read before the numbers of line 4 decide.")
print(f"Tool outputs and log: {R}/ (log/qual.log)\n")
REQS = [(f"ex4s-{N}-{F}-e", "STREAM REQUEST (hedgehog ex4, first + last picture)")]
for req, title in REQS:
    print(f"== {title}: {req}-s44/42/43")
    if not any(k.startswith(req + "-s") for k in FIRSTP):
        print("no pair measured: the case is missing in an arm (log: 'skip')\n")
        continue
    line("row (tool)", ["seed 44", "seed 42", "seed 43"], "3-seed mean", "threshold", "HOLD/MISS")
    firstpass(req)
    hedgehog(req, True)
    print()
print("Not in this table: line 8 (no tracking shot is rendered), VBench (fasth3-score only), the audio listen row, the seconds.")
run = text(f"{R}/log/qual.log").rsplit(" qual start: ", 1)[-1].splitlines()[1:]   # this run's lines only
fails = [x.strip() for x in run if " FAILED " in x or " skip " in x]
if fails:
    print("skipped or failed in the log (last 12):\n  " + "\n  ".join(fails[-12:]))
print("\nFor looking, every seed (pair = dense left, arm right, each side's difference video, frame minus previous x8, under its colour video; -diff.mp4 = the same"
      "\ndifference video at full size; crop sheets 2x at frames 8, 24, 120, rows start picture / dense / sparse; bgviz = bgstab's mask and swim maps):")
for req, _ in REQS:
    for s in SEEDS:
        k = f"{req}-s{s}"
        got = [p for p in [f"{PUB}/pair-{k}.mp4", f"{R}/look/{DN}-{k}-diff.mp4", f"{R}/look/{SP}-{k}-diff.mp4"]
               + sorted(glob.glob(f"{R}/look/{k}-*.png")) + sorted(glob.glob(f"{R}/bgviz/{k}.*.jpg")) if os.path.exists(p)]
        print("\n".join(got) if got else f"{k}: nothing written")
EOF
[ -s "$TAB" ] && log "table: $TAB"
log "qual done: $SP against $DN, fail=$fail, $seen of 3 seeds measured"
[ "$fail" = 0 ] && [ "$seen" = 3 ] && { echo "QUAL1581 DONE"; exit 0; }
echo "QUAL1581 NOT DONE (fail=$fail, $seen of 3 seeds measured: the FAILED and skip lines of $R/log/qual.log)"
exit 1
