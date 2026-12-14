#!/bin/bash
# flick1882.sh <label>: equal encodes (task 1801's crf 23 line), still-area flicker (F1 flickfair1883.py, F2
# flicker1634c.py own mask) and pulse (pulse1432.py) of one label's arm clips against R6, R4 (and C's own twin) and
# Console, per RULE.txt of task 1882. A clip is used only when its sha256 equals its line in box-sha256.txt.
# Out: reads/<label>/ raw tool outputs, flick.txt, flick.json. Resumes: finished outputs are skipped.
# Every CPU batch goes through fasth3-cpu, one at a time. Raw exports are only read.
set -u
L=${1:?usage: flick1882.sh <label>}
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project; CPU=$T/harness/bin/fasth3-cpu
PY=$R/python_env/bin/python; PYREF=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
D=/home/smarton/fasth3/data/flash-sol/nvidia-schedule; E=$D/enc23; SHA=$D/box-sha256.txt
O=/home/smarton/fasth3/private/flash-sol/nvidia-schedule/reads/$L
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
T6="t1882at-served st1s-n243-f6-t-s%s-d5"; T4="t1882bt-served st1s-n243-f4-t-s%s-d3"
E6="t1882af-served ex4s-n243-f6-e-s%s-d5"; E4="t1882bf-served ex4s-n243-f4-e-s%s-d3"
case $L in
    t1882at-served) K=t; ARM=st1s-n243-f6-t-s%s-d0; REFS=("R6 $T6" "R4 $T4") ;;
    t1882bt-served) K=t; ARM=st1s-n243-f4-t-s%s-d0; REFS=("R6 $T6" "R4 $T4") ;;
    t1882ct-served) K=t; ARM=st1s-n243-f4-t-s%s-d0-r; REFS=("R6 $T6" "R4 $T4" "twin t1882ct-served st1s-n243-f4-t-s%s-d3-r") ;;
    t1882bf-served) K=e; ARM=ex4s-n243-f4-e-s%s-d0; REFS=("R6 $E6" "R4 $E4") ;;
    t1882af-served) K=e; ARM=ex4s-n243-f6-e-s%s-d0; REFS=("R6 $E6" "R4 $E4") ;;
    *) echo "flick1882: unknown label $L" >&2; exit 2 ;;
esac
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') flick1882 $L: $*"; }
mkdir -p "$E/tmp" "$O/tmp" || exit 1
ST=$O/tmp/status.tsv; : > "$ST"
declare -A OK
complete() {   # <label> <file>: the local clip's sha256 is the box's line
    local k=$1/$2 want have
    [ -n "${OK[$k]:-}" ] && return "${OK[$k]}"
    OK[$k]=1
    [ -s "$D/$k" ] || return 1
    want=$(awk -v k="$k" '{n=$2; sub(/^\*/,"",n)} n==k{print $1}' "$SHA" 2> /dev/null | tail -1)
    [ -n "$want" ] || return 1
    have=$(sha256sum "$D/$k" | cut -c1-64)
    [ "$want" = "$have" ] && OK[$k]=0
    return "${OK[$k]}"
}
enc() {   # <src> <name>: $E/<name>-crf23.mp4, once
    local out=$E/$2-crf23.mp4 tmp=$E/tmp/$2-crf23.$$.mp4
    [ -s "$out" ] && return 0
    rm -f "$tmp"
    # shellcheck disable=SC2086
    "$CPU" ffmpeg -threads 4 -i "$1" $X264 -an "$tmp" < /dev/null > "$E/tmp/$2.log" 2>&1 && mv "$tmp" "$out" \
        || { rm -f "$tmp"; say "FAILED encode $2 (log $E/tmp/$2.log)"; return 1; }
}
use() {   # <label> <token>: sets C23 to the crf 23 clip, or says why not
    local n=$1-$2
    complete "$1" "$n.mp4" || { say "SKIP $n.mp4: not complete (no file, no line in box-sha256.txt, or sha256 differs)"; return 1; }
    enc "$D/$1/$n.mp4" "$n" || return 1
    C23=$E/$n-crf23.mp4
}
pulse() {   # <name>: pulse1432 read of its crf 23 clip
    local o=$O/pulse-$1.jsonl t=$O/tmp/pulse-$1 fw=4
    [ -s "$o" ] && return 0
    case $1 in *-f6-*) fw=6 ;; esac
    echo "$1|Flash t1882 crf23|$fw|$E/$1-crf23.mp4" > "$t.list"; rm -f "$t.jsonl"
    "$CPU" "$PY" -I "$T/t1438/pulse1432.py" read "$t.jsonl" "$t.list" > "$t.out" 2>&1 < /dev/null && mv "$t.jsonl" "$o" \
        || say "FAILED pulse $1 (see $t.out)"
}
T0=$(date +%s); FINE=()
for s in 42 43 44; do
    a=$(printf "$ARM" $s)
    if ! use "$L" "$a"; then
        for ref in "${REFS[@]}"; do read -r rn rl rf <<< "$ref"; printf '%s\t%s\tarm %s not complete\t-\n' $s "$rn" "$L-$a.mp4" >> "$ST"; done
        continue
    fi
    A23=$C23; pulse "$L-$a"
    # Console: as delivered (its own crf 23 export: task 1883's handling) and through our crf 23 line as well
    c=ttc-lx-st1s-t-s$s; con=/home/smarton/fasth3/data/flash-still/console-text/clips/$c/$c.mp4
    [ $K = e ] && { c=ttc-lx-ex4s-e-s$s; con=/home/smarton/fasth3/data/console-lines/clips/$c/$c.mp4; }
    con23=; oth=()
    if [ -s "$con" ]; then
        oth+=(--other "console=$con")
        enc "$con" "$c" && { con23=$E/$c-crf23.mp4; oth+=(--other "console23=$con23"); }
        x=$O/f2-s$s-console
        [ -n "$con23" ] && [ ! -s "$x.json" ] && { "$CPU" "$PY" -I "$T/t1700/flicker1634c.py" "$T/t1538" "$x.tmp" "$con" "$con23" > "$x.out" 2>&1 < /dev/null \
            && mv "$x.tmp" "$x.json" || say "FAILED F2 Console s$s (see $x.out)"; }
    else
        con=; say "no Console clip for seed $s ($c)"
    fi
    [ $K = e ] && { FINE+=("s$s-arm=$A23"); [ -n "$con" ] && FINE+=("s$s-console=$con"); }
    for ref in "${REFS[@]}"; do
        read -r rn rl rf <<< "$ref"; rt=$(printf "$rf" $s)
        use "$rl" "$rt" || { printf '%s\t%s\t%s not complete\t%s\n' $s "$rn" "$rl-$rt.mp4" "$rl-$rt" >> "$ST"; continue; }
        R23=$C23; pulse "$rl-$rt"
        printf '%s\t%s\tok\t%s\n' $s "$rn" "$rl-$rt" >> "$ST"
        [ $K = e ] && FINE+=("s$s-$rn=$R23")
        x=$O/f1-s$s-$rn
        [ -s "$x.json" ] && [ -s "$x.txt" ] || { "$CPU" "$PYREF" -I "$T/t1883/flickfair1883.py" --clip "ref=$R23" --clip "arm=$A23" ${oth[@]+"${oth[@]}"} \
            --label "$L-$a against $rn $rl-$rt, crf 23 equal encode" --out "$x.json" > "$x.txt.tmp" 2> "$x.err" < /dev/null \
            && mv "$x.txt.tmp" "$x.txt" || say "FAILED F1 s$s $rn (see $x.err)"; }
        x=$O/f2-s$s-$rn
        [ -s "$x.json" ] || { "$CPU" "$PY" -I "$T/t1700/flicker1634c.py" "$T/t1538" "$x.tmp" "$R23" "$A23" > "$x.out" 2>&1 < /dev/null \
            && mv "$x.tmp" "$x.json" || say "FAILED F2 s$s $rn (see $x.out)"; }
    done
done
# first + last: the two fixed windows (sign text, leaves); the tool skips labels already in fine.json
[ ${#FINE[@]} -gt 0 ] && { "$CPU" "$PY" -I "$T/t1882/tools/fine1781a.py" "$O/fine.json" "${FINE[@]}" > "$O/fine.out" 2>&1 < /dev/null || say "FAILED fine windows (see $O/fine.out)"; }
"$PY" -I - "$L" "$O" "$K" > "$O/tmp/flick.txt" 2> "$O/tmp/flick.err" <<'PYEOF' && mv "$O/tmp/flick.txt" "$O/flick.txt" || say "FAILED table (see $O/tmp/flick.err)"
import json, os, sys
L, O, K = sys.argv[1:4]
def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None
def amp(name):
    try:
        return json.loads(open(f"{O}/pulse-{name}.jsonl").readline())["still"]["amp"]
    except Exception:
        return None
def f(v, n=3):
    return "n/a" if v is None else f"{v:.{n}f}"
def pair(r, a, n=3):
    return f"{f(r, n)} / {f(a, n)} ({f(a / r if r and a is not None else None, 2)})"
def under(a, c):
    return None if a is None or c is None else ("yes" if a <= c else "no")
print(f"{L}: still-area flicker and pulse on the equal encode (task 1801's x264 veryfast crf 23 line). Grey levels of 255.")
print("A cell: reference / arm (arm : reference). F1 = flickfair1883 16x16 blocks, stillest 20 %, frames 24-last;")
print("F2 = flicker1634c own stillest 10 % of pixels; pulse = pulse1432 still amp on the crf 23 clips. 3 seeds: a small sample.")
print("Console = its clip as delivered (its own crf 23 export, task 1883's handling); [..] = that clip through our crf 23 line.")
res = dict(label=L, case="text" if K == "t" else "first + last", encode="task 1801 line, libx264 veryfast crf 23", seeds={})
fine = jl(f"{O}/fine.json") or {}
seen = []
for line in open(f"{O}/tmp/status.tsv"):
    s, rn, st, rname = line.rstrip("\n").split("\t")
    d = res["seeds"].setdefault(s, dict(refs={}))
    if s not in seen:
        seen.append(s)
    if st != "ok":
        d["refs"][rn] = dict(skipped=st)
        print(f"s{s} {rn}: skipped, {st}")
        continue
    arm = next(n[6:-6] for n in os.listdir(O) if n.startswith("pulse-" + L) and f"-s{s}-d0" in n) if True else None
    j1, j2, jc = jl(f"{O}/f1-s{s}-{rn}.json"), jl(f"{O}/f2-s{s}-{rn}.json"), jl(f"{O}/f2-s{s}-console.json")
    row = dict(ref=rname, arm=arm)
    out = f"s{s} {rn}: "
    if j1:
        c = j1["clips"]["arm"]; ot = j1.get("others", {})
        con, con23 = (ot.get("console") or {}).get("own"), (ot.get("console23") or {}).get("own")
        st_n = c["strict"]["blocks"] if c.get("strict") else 0
        row["f1"] = dict(both=dict(ref=c["both"]["ref"], arm=c["both"]["clip"], ratio=c["both"]["ratio"]), strict_blocks=st_n,
                         set_blocks=j1["blocks"], own=dict(ref=c["own"]["ref"], arm=c["own"]["clip"], ratio=c["own"]["ratio"]),
                         console_own=con, console_own_reencoded=con23, at_or_under_console=under(c["own"]["clip"], con),
                         at_or_under_console_reencoded=under(c["own"]["clip"], con23), frames=j1["frames"])
        out += (f"F1 both {pair(c['both']['ref'], c['both']['clip'])} [strict {st_n} of {j1['blocks']} blocks], "
                f"own {pair(c['own']['ref'], c['own']['clip'])}, ")
        out += (f"Console own {f(con)} [{f(con23)}], at or under Console: {under(c['own']['clip'], con)} [{under(c['own']['clip'], con23)}]"
                if con is not None else "no Console clip")
    else:
        out += "F1 no output"
    if j2:
        r, a = j2["base"]["on_own_mask"], j2["arm"]["on_own_mask"]
        con = jc["base"]["on_own_mask"] if jc else None; con23 = jc["arm"]["on_own_mask"] if jc else None
        row["f2_own_mask"] = dict(ref=r, arm=a, ratio=a / r if r else None, console=con, console_reencoded=con23,
                                  at_or_under_console=under(a, con), at_or_under_console_reencoded=under(a, con23))
        out += f"; F2 own {pair(r, a, 4)}"
        out += f", Console {f(con, 4)} [{f(con23, 4)}]: {under(a, con)} [{under(a, con23)}]" if jc else ", no Console"
    else:
        out += "; F2 no output"
    pr, pa = amp(rname), amp(arm)
    row["pulse_still_amp"] = dict(ref=pr, arm=pa)
    out += f"; pulse {f(pr, 4)} / {f(pa, 4)}"
    d["refs"][rn] = row
    print(out)
if K == "e":
    for s in seen:
        got = {k[len(s) + 2:]: v[:2] for k, v in fine.items() if k.startswith(f"s{s}-")}
        if got:
            res["seeds"][s]["windows_sign_text_leaves"] = got
            print(f"s{s} windows (fine1781a, sign text / leaves): " + ", ".join(f"{k} {v[0]:.4f} / {v[1]:.4f}" for k, v in got.items()))
with open(f"{O}/flick.json.tmp", "w") as fo:
    json.dump(res, fo, indent=1)
os.replace(f"{O}/flick.json.tmp", f"{O}/flick.json")
PYEOF
say "FLICK1882_DONE $(grep -c . "$O/flick.txt" 2> /dev/null) lines in $O/flick.txt, $(( $(date +%s) - T0 )) s"
