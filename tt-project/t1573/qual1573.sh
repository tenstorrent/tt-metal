#!/bin/bash
# qual1573.sh: task 1573's picture rows (CPU only), cut from t1488/qual1488.sh to the one request of this task
# (HyperFlow Flash, 15 s, first keyframe: ex4s-n362-f6-a) and to the rows RULE-port-add-1573.txt names. The tools are
# the ones qual1488.sh calls, called the same way; the first-pass code is its own, unchanged. An arm against arm 1a
# from the same start noise, per seed 44, 42, 43:
#   first pass (PSNR of the frames, PCC of the frames and of the latent, cosine of the sound; decides nothing alone),
#   still-pixel flicker on the sign text and on the leaves, fur detail at frame 120, luma at frames 0, 8, 24, 120
#   (and frame 0 against the start picture), pulse, background stability (bgstab ratio_own, line 1.10 every seed),
#   and the audio rows of t1526/audio1526.py (LUFS, clipped share, noise floor).
# Each row is printed with its line from the rule and PASS or MISS; with a spread arm (1d) the spread |1a - 1d| of
# the three-seed means stands beside it and a miss is named tolerated (within the spread), within 3 times the
# spread, or beyond it.
# For looking, per seed: a side-by-side clip (1a left, the arm right, both labelled), a page with the two
# difference videos under the colour pair, and 2x crops of the sign text, the leaves and the fur.
#   qual1573.sh <ARM label> <1a label> [<spread label>|-]       e.g. qual1573.sh flashld-f1b flashoff-f1a flashld-f1d
# Reads <root>/out/<label>/ (root: T1526_ROOT, default /home/smarton/fasth3/data/t1526). Writes only under
# QUAL_PAIRS (default <root>/out/pairs-1573): m/ holds what is measured per clip (shared by every pair, so 1a is
# measured once), <ARM>-vs-<1a>/ the pair's own files, and the table QUAL-1573-<ARM>-vs-<1a>.txt.
# Other settings: QUAL_SEEDS (default "44 42 43"), QUAL_LOOK (seeds that get the videos and crops, default all),
# QUAL_LEFT / QUAL_RIGHT (the labels drawn on the pair; no comma, colon or quote).
# One fasth3-cpu process at a time. A rerun skips every output that is there; a missing clip is skipped with a log
# line; a failed tool logs "FAILED <what>" and the script goes on (exit 1 at the end). No VBench here: vb1573.py.
set -u
[ $# -ge 2 ] || { echo "usage: qual1573.sh <ARM label> <1a label> [<spread label>|-]"; exit 2; }
ARM=$1; BASE=$2; SPREAD=${3:--}; [ "$SPREAD" != "$ARM" ] || SPREAD=-
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                # the start picture the chat-run scripts were run with
SC=/home/smarton/fasth3/private/sharp-chili
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png: the picture the jobs were given
ROOT=${T1526_ROOT:-/home/smarton/fasth3/data/t1526}
OUT=$ROOT/out
PAIRS=${QUAL_PAIRS:-$OUT/pairs-1573}
M=$PAIRS/m
R=$PAIRS/$ARM-vs-$BASE
TAB=$PAIRS/QUAL-1573-$ARM-vs-$BASE.txt
REQ=${QUAL_REQ:-ex4s-n362-f6-a}
SEEDS=${QUAL_SEEDS:-44 42 43}
LOOK=${QUAL_LOOK:-$SEEDS}
LEFT=${QUAL_LEFT:-1a $BASE}; RIGHT=${QUAL_RIGHT:-$ARM}
BOX=100,330,320,240                          # the fur (perframe.py's window, 1344x768)
WINDOWS="signtext:1150,300,192,192 leaves:0,270,192,192 fur:$BOX"   # method.py's static_text and static_leaves windows
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
[ -d "$OUT/$ARM" ] && [ -d "$OUT/$BASE" ] || { echo "no $OUT/$ARM or no $OUT/$BASE"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$M"/{clips,fr,method,pf-fur,dark,pulse,look,log,tmp/exp} "$R"/{first,steps,bg,bgviz,look,log,tmp} || exit 3
fail=0
log() { echo "$(TZ=America/Toronto date '+%F %H:%M:%S EST') $*" | tee -a "$R/log/qual.log"; }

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
raw() {  # raw <clip name>: the one export line of every clip (measure1345.py export --arms raw) -> m/clips/<name>-raw.mp4
    local n=$1 t=$SECONDS
    [ -s "$M/clips/$n-raw.mp4" ] && return 0
    "$CPU" "$PY" -I "$M5" export "$M/fr/$n.yuv" "$FR/ex4-first.png" "$M/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$M/tmp/exp/$n-raw.mp4" ] && mv "$M/tmp/exp/$n-raw.mp4" "$M/clips/$n-raw.mp4" && { log "ok export $n $((SECONDS - t))s"; return 0; }
    rm -f "$M/tmp/exp/$n-raw.mp4"; log "FAILED export $n"; fail=1; return 1
}
# one <label> <key>: what is measured on one clip alone (shared folder m/): links, export, pulse, flicker, fur, luma
one() {
    local a=$1 k=$2 n=$1-$2 c
    [ -s "$OUT/$a/$n.json" ] && [ -s "$OUT/$a/frames/$n.yuv" ] || { log "skip $n: no record or no frames under $OUT/$a"; return 1; }
    ln -sf "$OUT/$a/frames/$n.yuv" "$M/fr/$n.yuv"; ln -sf "$OUT/$a/frames/$n.audio.npy" "$M/fr/$n.aud.npy"
    raw "$n" || return 1
    c=$M/clips/$n-raw.mp4
    echo "$n|HyperFlow Flash $a|6|$c" > "$M/tmp/pulse.$n.list"
    fo pulse "$M/pulse/$n.jsonl" "$CPU" "$PY" -I "$PULSE" read @TMP@ "$M/tmp/pulse.$n.list"
    fo method "$M/method/$n-raw.json" "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
    so pf-fur "$M/pf-fur/$n-raw.txt" env BOX=$BOX MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
    so dark "$M/dark/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
    return 0
}

# first pass of one pair (qual1488.sh's code, unchanged): noise sha256 of the two records, luma PSNR of the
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
    out[k] = {x: r.get(x) for x in ("job", "tree", "sol_schedule", "vsa_sparsity", "dynamic_length", "forwards", "call_s", "noise_error", "bucket")}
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

log "qual start: $ARM against $BASE (1a), spread arm $SPREAD, $REQ, seeds $SEEDS"
for s in $SEEDS; do
    k=$REQ-s$s; d=$BASE-$k; p=$ARM-$k
    one "$BASE" "$k" && one "$ARM" "$k" || { log "skip pair $k"; fail=1; continue; }
    [ "$SPREAD" = - ] || one "$SPREAD" "$k" || true
    cd=$M/clips/$d-raw.mp4; cp=$M/clips/$p-raw.mp4
    so first "$R/first/$k.json" "$CPU" "$PY" -I -c "$FIRST" "$OUT/$BASE/$d" "$OUT/$ARM/$p"
    # frame 0 against the start picture, and the arm's frames against 1a's (PCC, PSNR): steps1429.py rows
    fo steps "$R/steps/$d.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$M/fr/$d.yuv" "$M/fr/$d.yuv" "$FR/ex4-first.png" -
    fo steps "$R/steps/$p.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$M/fr/$d.yuv" "$M/fr/$p.yuv" "$FR/ex4-first.png" -
    echo "$k $cd $cp" > "$R/tmp/bg.$k.pairs"
    fo bg "$R/bg/$k.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$k.pairs" --out @TMP@ --viz "$R/bgviz"
    case " $LOOK " in *" $s "*)   # for looking: 1a left, the arm right; the difference videos under them; the crops
        for n in "$d" "$p"; do
            fo diff "$M/look/$n-diff.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$M/clips/$n-raw.mp4" -vf "$DIFF" $X264 -an @TMP@
        done
        txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
        fo sbs "$R/look/$k-$BASE-left-$ARM-right.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$cd" -i "$cp" -filter_complex \
            "[0:v]drawtext=text='$LEFT':$txt[a];[1:v]drawtext=text='$RIGHT':$txt[b];[a][b]hstack=inputs=2" $X264 -an @TMP@
        [ -s "$M/look/$d-diff.mp4" ] && [ -s "$M/look/$p-diff.mp4" ] && [ -s "$R/look/$k-$BASE-left-$ARM-right.mp4" ] && \
            fo page "$R/look/$k-page.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$R/look/$k-$BASE-left-$ARM-right.mp4" -i "$M/look/$d-diff.mp4" \
                -i "$M/look/$p-diff.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
        for w in $WINDOWS; do
            fo crops "$R/look/$k-${w%%:*}.png" "$CPU" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" 8,24,120 "start picture=$FR/ex4-first.png" "$LEFT=$cd" "$RIGHT=$cp"
        done ;;
    esac
    log "measured $k"
done
# the audio rows as t1526/audio1526.py gives them (its own AGAINST lines need task 1526's labels: the table below
# judges its per-clip numbers by this task's lines)
rm -f "$R/audio.txt"
# shellcheck disable=SC2046
so audio "$R/audio.txt" "$CPU" "$PY" -I "$T/t1526/audio1526.py" "$ROOT" "$BASE" "$ARM" $([ "$SPREAD" = - ] || echo "$SPREAD")

# the rows table
"$CPU" "$PY" -I - "$PAIRS" "$ARM" "$BASE" "$SPREAD" "$REQ" "$SEEDS" > "$R/tmp/QUAL.txt" 2>> "$R/log/table.err" <<'EOF' && mv "$R/tmp/QUAL.txt" "$TAB" || { log "FAILED table"; fail=1; }
import json, os, re, sys, time
PAIRS, ARM, BASE, SPREAD, REQ, SEEDS = sys.argv[1:7]
SEEDS = SEEDS.split()
SPREAD = None if SPREAD == "-" else SPREAD
M, R = f"{PAIRS}/m", f"{PAIRS}/{ARM}-vs-{BASE}"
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

def num(x):
    try:
        return float(x)
    except Exception:
        return None

CACHE = {}
def clip(label, s):
    """the measures of one clip from the tools' own outputs (qual1488.sh's reading of them)"""
    n = f"{label}-{REQ}-s{s}"
    if n in CACHE:
        return CACHE[n]
    r = {}
    m = jload(f"{M}/method/{n}-raw.json") or {}
    r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
    pu = jlines(f"{M}/pulse/{n}.jsonl")
    if pu:
        r["pulse"] = (pu[-1].get("still") or {}).get("amp")
        r["pulse_fur"] = (pu[-1].get("fur") or {}).get("amp")
        r["pulse_sign"] = (pu[-1].get("sign") or {}).get("amp")
    try:
        L = text(f"{M}/pf-fur/{n}-raw.txt").splitlines()
        fr = [x for x in L if x.strip().startswith("frame")][0].split(":", 1)[1].split()
        de = [x for x in L if x.strip().startswith("detail")][0].split(":", 1)[1].split()
        for f, v in zip(fr, de):
            r["fur" + f] = float(v)
    except Exception:
        pass
    for line in text(f"{M}/dark/{n}-raw.txt").splitlines():
        if "mean Y" in line:
            for f, y in re.findall(r"f(\d+) ([\d.]+)/", line):
                r["Y" + f] = float(y)
        g = re.search(r"frame (\d+)\s+vs frame 0 on still pixels: Y = ([\d.]+)\*Y0", line)
        if g:
            r["slope" + g.group(1)] = float(g.group(2))
        g = re.search(r"picture mean 601 ([\d.]+)", line)
        if g:
            r["picY"] = float(g.group(1))
    for pair in (f"{PAIRS}/{label}-vs-{BASE}", R):
        st = jload(f"{pair}/steps/{n}.json")
        if st:
            for key in ("psnr_first_vs_start_picture", "pcc_vs_S", "psnr_vs_S_mean"):
                r[key] = st.get(key)
            break
    a = re.search(r"^%s\s.*?LUFS\s+(\S+)\s+own\s+(\S+)\s+clipped\s+(\S+) %%.*?floor\s+(\S+) dB" % re.escape(n), text(f"{R}/audio.txt"), re.M)
    if a:
        r["lufs"], r["clipped"], r["floor"] = num(a.group(1)), num(a.group(3)), num(a.group(4))
    CACHE[n] = r
    return r

def mean(v):
    return sum(v) / len(v)

def judge(kind, x, a, b):
    """(pass?, miss): ratio a <= x*b; le a <= b; gt a not lower than b by x or more; abs within x; ge a not more than
    x under b; hi a not more than x over b"""
    if kind == "hi":
        return a - b <= x + 1e-9, a - b
    if kind == "ratio":
        return a <= x * b + 1e-9, a - b
    if kind == "le":
        return a <= b + 1e-9, a - b
    if kind == "gt":
        return round(a - b, 6) > -x, b - a
    if kind == "ge":
        return round(a - b, 6) >= -x, b - a
    return abs(round(a - b, 6)) <= x, abs(a - b)

HEAD = f"{'row':<40}" + "".join(f"{'s' + s + ' arm/1a':>19}" for s in SEEDS) + f"{'mean arm':>11}{'mean 1a':>11}  {'line of the rule':<44} {'verdict':<34} spread |1a - 1d|"
def solo(name, nd, get):
    """a first-pass row: the arm against 1a is one number a seed"""
    v = [get(s) for s in SEEDS]
    got = [x for x in v if x is not None]
    print(f"{name:<40}" + "".join(f"{'n/a' if x is None else format(x, '.%df' % nd):>19}" for x in v)
          + f"{(format(mean(got), '.%df' % nd) if got else 'n/a'):>11}{'-':>11}  {'posted, decides nothing alone':<44} {'posted':<34} -")

def emit(name, key, nd, kind=None, x=None, thr="posted, decides nothing alone", get=None, why="no tool output (see FAILED in the log)"):
    get = get or (lambda label, s: clip(label, s).get(key))
    cells, av, bv, sv = [], [], [], []
    for s in SEEDS:
        a, b = get(ARM, s), get(BASE, s)
        if a is None or b is None:
            cells.append("n/a")
            continue
        av.append(a); bv.append(b)
        cells.append(f"{a:.{nd}f}/{b:.{nd}f}")
        if SPREAD and get(SPREAD, s) is not None:
            sv.append(get(SPREAD, s))
    if not av:
        print(f"{name:<40}" + "".join(f"{c:>19}" for c in cells) + f"{'n/a':>11}{'n/a':>11}  {thr:<44} n/a: {why}")
        return
    ma, mb = mean(av), mean(bv)
    spread = abs(mb - mean(sv)) if len(sv) == len(bv) and sv else None
    stxt = "no spread arm" if not SPREAD else "n/a" if spread is None else f"{spread:.{nd}f} (1d mean {mean(sv):.{nd}f})"
    if kind is None:
        verdict = "posted"
    else:
        good, miss = judge(kind, x, ma, mb)
        if good:
            verdict = "PASS"
        elif spread is None:
            verdict = "MISS"
        elif miss <= spread + 1e-9:
            verdict = "MISS, TOLERATED (within the spread)"
        elif miss <= 3 * spread + 1e-9:
            verdict = "MISS within 3 times the spread"
        else:
            verdict = "MISS beyond 3 times the spread"
        if len(av) < 3:
            verdict += f" ({len(av)} of 3 seeds)"
    print(f"{name:<40}" + "".join(f"{c:>19}" for c in cells) + f"{ma:>11.{nd}f}{mb:>11.{nd}f}  {thr:<44} {verdict:<34} {stxt}")

FIRSTP = {s: jload(f"{R}/first/{REQ}-s{s}.json") for s in SEEDS}
def firstp(key):
    return lambda s: (FIRSTP.get(s) or {}).get(key)

print(f"QUAL-1573 {ARM} against {BASE} (1a), {REQ}, seeds {' '.join(SEEDS)}; spread arm {SPREAD or 'none'}; {time.strftime('%F %H:%M EST')}")
print(f"files: {R} (pair), {M} (per clip)")
for s in SEEDS:
    fp = FIRSTP.get(s) or {}
    print(f"seed {s}: start noise {'the same' if fp.get('noise_equal') else 'NOT THE SAME (the rows of this seed are not a comparison)' if fp else 'pair not measured'}"
          + (f"; buckets arm {fp['sparse'].get('bucket')} / 1a {fp['dense'].get('bucket')}; calls {fp['sparse'].get('call_s')} / {fp['dense'].get('call_s')} s" if fp else ""))
print()
print(HEAD)
solo("FIRST PASS frames PSNR dB (arm vs 1a)", 2, firstp("psnr_mean"))
solo("FIRST PASS frames PCC (steps1429)", 5, lambda s: clip(ARM, s).get("pcc_vs_S"))
solo("FIRST PASS latent PCC", 5, firstp("pcc_latent"))
solo("FIRST PASS audio cosine", 5, firstp("audio_cos"))
emit("FLICKER sign text (method static_text)", "text", 3, "ratio", 1.03, "mean <= 1.03 x 1a")
emit("FLICKER leaves (method static_leaves)", "leaves", 3, "ratio", 1.03, "mean <= 1.03 x 1a")
emit("FUR DETAIL frame 120 (perframe)", "fur120", 2, "gt", 0.10, "mean not lower than 1a by 0.10 or more")
for f in (0, 8, 24, 120):
    emit(f"LUMA mean Y frame {f} (dark)", f"Y{f}", 1, "abs", 1.0, "mean within 1.0 grey level of 1a")
for f in (8, 24, 120):
    emit(f"  contrast: Y slope frame {f} vs frame 0", f"slope{f}", 3, thr="posted: under 1a's = contrast loss, a defect")
emit("  frame 0 vs start picture dB", "psnr_first_vs_start_picture", 2, "ge", 1.0, "mean not over 1.0 dB under 1a")
emit("PULSE still pixels amp (pulse1432)", "pulse", 4, "le", None, "mean not higher than 1a's",
     why="pulse1432 finds under 2000 still pixels (the camera moves): the two windows below carry the line")
emit("PULSE fur window amp (pulse1432)", "pulse_fur", 4, "le", None, "mean not higher than 1a's")
emit("PULSE sign window amp (pulse1432)", "pulse_sign", 4, "le", None, "mean not higher than 1a's")
emit("AUDIO LUFS (audio1526)", "lufs", 2, "abs", 2.0, "mean within 2 LU of 1a")
emit("AUDIO clipped share % (audio1526)", "clipped", 6, "le", None, "mean not above 1a's")
emit("AUDIO noise floor dB (audio1526)", "floor", 2, "hi", 3.0, "mean at most 3 dB over 1a's")

# background stability: bgstab.py on the pair (ratio_own = the arm's background swim over 1a's own); line 1.10 on every seed
def bgrow(label, s):
    return (jlines(f"{PAIRS}/{label}-vs-{BASE}/bg/{REQ}-s{s}.jsonl") or [None])[-1]
cells, vals, outside, notes = [], [], [], []
for s in SEEDS:
    r = bgrow(ARM, s)
    if not r or r.get("ratio_own") is None:
        cells.append("n/a"); notes.append(f"s{s}: " + ("no bgstab.py output" if not r else "bgstab: " + str(r.get("why", "no ratio_own"))))
        continue
    v = r["ratio_own"]; vals.append(v); outside += [s] if v > 1.10 + 1e-9 else []
    cells.append(f"{v:.3f}" + ("*" if v > 1.10 + 1e-9 else "") + ("" if r.get("valid") else " (nv)"))
    if not r.get("valid"):
        notes.append(f"s{s}: bgstab calls the pair not valid ({r.get('why', 'no reason given')})")
    d, a = r.get("dense") or {}, r.get("arm") or {}
    notes.append(f"s{s}: camera {a.get('own', {}).get('cam_px', a.get('cam_px', float('nan'))):.2f}/{d.get('cam_px', float('nan')):.2f} px a frame, static share {a.get('static_frac', float('nan')):.2f}/{d.get('static_frac', float('nan')):.2f}")
sp = [r["ratio_own"] for r in (bgrow(SPREAD, s) for s in SEEDS) if r and r.get("ratio_own") is not None] if SPREAD else []
verdict = "n/a" if not vals else ("PASS" if not outside else "MISS: the cell swims on seed " + ", ".join(outside)) + (f" ({len(vals)} of 3 seeds)" if len(vals) < 3 else "")
stxt = "no spread arm" if not SPREAD else "n/a (the 1d pair is not measured)" if not sp else f"1d against 1a: {' '.join('%.3f' % v for v in sp)} (a hard line: no tolerance)"
print(f"{'BACKGROUND ratio_own (bgstab)':<40}" + "".join(f"{c:>19}" for c in cells) + f"{(mean(vals) if vals else float('nan')):>11.3f}{1.0:>11.3f}  {'at most 1.10 on every seed (* outside)':<44} {verdict:<34} {stxt}")
for n in notes:
    print("    " + n)
pic = clip(BASE, SEEDS[0]).get("picY")
print()
print(f"start picture mean Y (601): {pic if pic is not None else 'n/a'}. VBench: vb1573.py. By eye, per seed, under {R}/look/:")
for s in SEEDS:
    k = f"{REQ}-s{s}"
    got = [f for f in (f"{k}-{BASE}-left-{ARM}-right.mp4", f"{k}-page.mp4", f"{k}-signtext.png", f"{k}-leaves.png", f"{k}-fur.png") if os.path.exists(f"{R}/look/{f}")]
    print(f"  seed {s}: " + (", ".join(got) if got else "no video or crop written"))
EOF
[ ! -s "$TAB" ] || cat "$TAB"
log "qual end fail=$fail: $TAB"
exit $fail
