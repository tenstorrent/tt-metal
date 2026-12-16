#!/bin/bash
# GL.4 (OWNER 2026-12-16): the CPU goldens of the packed 4x2k long-history check, layers 0-2 at 512k: four request rungs
# s524288_c2048_l02_r0..r3 (text agentic_cc from offset 0 / 131072 / 262144 / 393216, 256 chunks of 2048), each at
# native (fp32, the target) and official (bf16, the margin) = 8 passes. CPU only, no device. Written for bgdepyc01
# (2 x EPYC 7543: 64 cores / 128 threads, NUMA node 0 = CPUs 0-31,64-95, node 1 = 32-63,96-127, 251 GB) and runs on
# any Linux box with this repo and python_env (it reads the topology from lscpu).
#
#   bash .../results/GL.4_golden.sh                       # SMOKE first (below), then this: the 4 rungs x 2 passes
#   SMOKE=1 bash .../results/GL.4_golden.sh               # the smoke: rungs s4096_c2048_l02_r0..r3 (2 chunks each)
#   SMOKE=1 SMOKE_CHUNKS=4 bash ...                       # the smoke rungs at 4 chunks (BRINGUP_SMOKE_CHUNKS)
#   RUNGS="s524288_c2048_l02_r2" PASSES="native" bash ... # a subset (a pass whose golden exists is reused, F75)
#
# Knobs (environment):
#   RUNGS        space-separated ladder rungs (default: the 4 request rungs; SMOKE=1: the 4 smoke rungs)
#   PASSES       native official (default both)
#   CONCURRENCY  passes at once (default 4); capped by the slots the machine has (16 physical cores each)
#   SMOKE        1: the smoke rungs; SMOKE_CHUNKS=n gives them n chunks (default 2)
#   GL4_LOG_DIR  logs, pids, rcs, per-pass metrics (default <art>/runs/galaxy_8x4-full/gl4)
#   BRINGUP_ART  the artifact root (spec paths.art; <root>/deepseek_v41_flash_d_p/{hf_full,input/...} under it)
#   BRINGUP_HF   the checkpoint dir (default <art>/hf_full)
#   BRINGUP_GOLDEN  where the goldens are written (spec paths.golden; on another machine: a local dir)
#   SYNC         auto (default: the node-local mirror sync after --set when BRINGUP_GOLDEN is unset and the smoke is
#                at its spec size, i.e. on the Galaxy host) | 0 | 1
# Every pass: 16 torch threads (DS41-241: the reference's fp32 sums depend on the thread count; every pass of one
# golden the same), pinned to one NUMA node (numactl --cpunodebind=N --membind=N, two passes a node on bgdepyc01) and
# 16 physical cores of it (taskset; one thread a core, the SMT siblings left idle), nice 19. Per rung, after both
# passes: generate_golden --set (verifies the native golden, writes drift-<rung>.json from the official golden).
# Waiting from elsewhere (agent rule 25): on <log>/<rung>/{native,official,set}.rc, never on a pgrep pattern.
set -u
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
cd "$REPO" || exit 2
if [ ! -f python_env/bin/activate ]; then
    echo "GL.4 self-check FAILED: no python_env in $REPO (create it as the repo's README says)" >&2
    exit 2
fi
# shellcheck disable=SC1091
source python_env/bin/activate
export PYTHONPATH=$REPO
SPEC=models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml
THREADS=16
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
    RUNGS=${RUNGS:-s4096_c2048_l02_r0 s4096_c2048_l02_r1 s4096_c2048_l02_r2 s4096_c2048_l02_r3}
    if [ -n "${SMOKE_CHUNKS:-}" ]; then
        export BRINGUP_SMOKE_CHUNKS=$SMOKE_CHUNKS
    fi
else
    RUNGS=${RUNGS:-s524288_c2048_l02_r0 s524288_c2048_l02_r1 s524288_c2048_l02_r2 s524288_c2048_l02_r3}
fi
PASSES=${PASSES:-native official}
CONCURRENCY=${CONCURRENCY:-4}
export BRINGUP_CPU_THREADS=$THREADS OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
unset BRINGUP_TASK BRINGUP_METRIC_SUFFIX BRINGUP_POS_TOKENS

# ---- self-check of the inputs (imports, checkpoint, text, prompt); prints the paths it will use
INFO=$(mktemp)
# shellcheck disable=SC2086
python - "$SPEC" "$INFO" $RUNGS <<'PY'
import hashlib, json, os, re, sys
spec_path, info_path, rungs = sys.argv[1], sys.argv[2], sys.argv[3:]
bad = []
def fail(msg):
    bad.append(msg)
try:
    import torch, safetensors  # noqa: F401
    from models.demos.common.bringup.core.spec import Spec
    from models.demos.common.bringup.reference import generate_golden, drift, texts, prompt  # noqa: F401
    from models.demos.common.bringup.reference.golden import rung_dir, official_dir
    spec = Spec.load(spec_path)
    spec.hooks()
    import models.demos.deepseek_v41_flash_d_p.reference.ds41_ref  # noqa: F401
except Exception as e:  # noqa: BLE001
    print(f"GL.4 self-check FAILED: python imports: {type(e).__name__}: {e}\n  (python_env of this repo at this "
          "commit; torch, safetensors, transformers)", file=sys.stderr)
    sys.exit(2)
REV = "5254448103b6254fc646dacbca1cbbf20e9216c1"
# the checkpoint at revision REV: its config and shard index as downloaded at that revision (sha256), every shard the
# index names present (the loader opens the checkpoint; only layers 0-2 and the embedding are read)
PIN = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
}
if str(spec.get("hf.revision")) != REV:
    fail(f"the spec's hf.revision is {spec.get('hf.revision')}, this script is pinned to {REV}")
hf = spec.hf_dir
for f, want in PIN.items():
    p = hf / f
    if not p.is_file():
        fail(f"checkpoint: {p} missing (HF {spec.data['hf_id']} at revision {REV}; BRINGUP_HF or BRINGUP_ART)")
    elif hashlib.sha256(p.read_bytes()).hexdigest() != want:
        fail(f"checkpoint: {p} is not the file of revision {REV} (sha256 differs)")
idx = hf / "model.safetensors.index.json"
if idx.is_file():
    # the shards these goldens read: layers 0-2 (layer 1's engram table included) and the model-level tensors; the
    # vision / aligner / image / MTP shards are never read (owner: text decoder only) and may be absent; ~118 GB
    wm = json.loads(idx.read_text())["weight_map"]
    skip = ("vision.", "mtp.", "aligner.", "image_")
    shards = sorted({v for k, v in wm.items()
                     if re.match(r"layers\.[012]\.", k) or (not k.startswith("layers.") and not k.startswith(skip))})
    miss = [s for s in shards if not (hf / s).is_file() or (hf / s).stat().st_size == 0]
    if miss:
        fail(f"checkpoint: {len(miss)} of the {len(shards)} shards layers 0-2 need are missing or empty under {hf}: "
             f"{miss} (needed: {shards})")
for f in ("tokenizer.json", "tokenizer_config.json", "inference/model.py"):
    if not (hf / f).is_file():
        fail(f"checkpoint: {hf / f} missing")
# the text: the agentic_cc cache (reference/texts.py F287) and its ids' hash; every rung's slice inside it
TEXT_SHA = "bffdee742ae2d1dffe91f6fde8388d87fc2d47c0cbbbff48a9e4d82d90340eaa"
need, names = {}, set()
for r in rungs:
    try:
        rr = spec.rung(r)
    except Exception as e:  # noqa: BLE001
        fail(f"rung {r}: {e}")
        continue
    if not rr.get("text"):
        fail(f"rung {r}: no text (not a long-text rung)")
        continue
    names.add(rr["text"])
    need[rr["text"]] = max(need.get(rr["text"], 0), int(rr.get("text_offset") or 0) + int(rr["seq"]))
for t in sorted(names):
    p = texts.path(spec, t)
    if not p.is_file():
        fail(f"text: {p} missing (the {t} cache: copy it from the Galaxy host's <art>/input/texts/{t}.json)")
        continue
    rec = json.loads(p.read_text())
    h = hashlib.sha256(json.dumps(rec["token_ids"]).encode()).hexdigest()
    if h != rec.get("sha256") or (t == "agentic_cc" and h != TEXT_SHA):
        fail(f"text: {p}: its ids' sha256 {h[:12]} is not the pinned {TEXT_SHA[:12]}")
    if rec["n"] < need[t]:
        fail(f"text: {t} has {rec['n']} tokens < {need[t]} (offset + seq of the longest rung)")
pp = prompt.prompt_path(spec)
if not pp.is_file():
    fail(f"prompt: {pp} missing (generate_golden records it; copy <art>/input/prompt.json from the Galaxy host)")
if bad:
    print("GL.4 self-check FAILED:\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(2)
gr = spec.golden_root
gr.mkdir(parents=True, exist_ok=True)
st = os.statvfs(gr)
with open(info_path, "w") as f:
    f.write(f"ART={spec.art}\nHF={hf}\nGOLDEN={gr}\nFREE_GB={st.f_bavail * st.f_frsize // 2**30}\n")
    for r in rungs:
        f.write(f"DIR_{r}={rung_dir(spec, spec.rung(r))}\nODIR_{r}={official_dir(spec, spec.rung(r))}\n")
print(f"GL.4 self-check ok: checkpoint {hf} (revision {REV}), text(s) {sorted(names)}, prompt {pp}")
PY
rc=$?
if [ $rc -ne 0 ]; then
    rm -f "$INFO"
    exit $rc
fi
ART=$(sed -n 's/^ART=//p' "$INFO")
GOLDEN=$(sed -n 's/^GOLDEN=//p' "$INFO")
echo "  art $ART; goldens -> $GOLDEN ($(sed -n 's/^FREE_GB=//p' "$INFO") GB free)"
LOG=${GL4_LOG_DIR:-$ART/runs/galaxy_8x4-full/gl4}
mkdir -p "$LOG"
cp "$INFO" "$LOG/paths.env"
rm -f "$INFO"

# ---- slots: 16 physical cores of one NUMA node each, the nodes interleaved (slot 0 node 0, slot 1 node 1, ...)
SLOTS=$(lscpu -p=CPU,CORE,NODE | grep -v '^#' | python -c '
import sys
first = {}
for line in sys.stdin:
    cpu, core, node = (int(x or 0) for x in line.strip().split(","))
    first.setdefault((node, core), cpu)  # a physical core -> its first logical CPU (the SMT sibling left idle)
by = {}
for (node, core), cpu in sorted(first.items()):
    by.setdefault(node, []).append(cpu)
groups = {n: [c[i : i + 16] for i in range(0, len(c) - 15, 16)] for n, c in by.items()}
while any(groups.values()):
    for n in sorted(groups):
        if groups[n]:
            print(n, ",".join(map(str, groups[n].pop(0))))
')
NODES=$(lscpu -p=NODE | grep -v '^#' | sort -u | wc -l)
NUMA=0
if command -v numactl >/dev/null 2>&1; then
    NUMA=1
elif [ "$NODES" -gt 1 ]; then
    echo "GL.4 self-check FAILED: $NODES NUMA nodes but no numactl (install it: apt install numactl)" >&2
    exit 2
fi
NSLOT=$(echo "$SLOTS" | grep -c .)
W=$CONCURRENCY
[ "$W" -gt "$NSLOT" ] && W=$NSLOT
if [ "$W" -lt 1 ]; then
    echo "GL.4: no 16-core slot on this machine" >&2
    exit 2
fi
echo "  $NODES NUMA node(s), $NSLOT slots of 16 physical cores; $W passes at once; numactl $([ $NUMA = 1 ] && echo on || echo 'off (one node)')"

# ---- the job queue: per rung its passes, in order (with 4 workers two rungs run at once, both passes each)
Q=$LOG/queue
: >"$Q"
for r in $RUNGS; do
    for p in $PASSES; do
        echo "$r $p" >>"$Q"
        rm -f "$LOG/$r/$p.rc"
    done
    rm -f "$LOG/$r/set.rc"
    rmdir "$LOG/$r/set.claim" 2>/dev/null
    mkdir -p "$LOG/$r"
done
take_job() {
    (
        flock 9
        j=$(head -n 1 "$Q")
        [ -n "$j" ] || exit 1
        sed -i 1d "$Q"
        echo "$j"
    ) 9>"$Q.lock"
}
GG=(python -m models.demos.common.bringup.reference.generate_golden --spec "$SPEC")

pass_done() { # rung pass: this run's pass ended rc 0, or (not in PASSES) its golden exists
    local r=$1 p=$2 d
    if [ -f "$LOG/$r/$p.rc" ]; then
        [ "$(cat "$LOG/$r/$p.rc")" = 0 ]
        return
    fi
    case " $PASSES " in *" $p "*) return 1 ;; esac
    d=$(sed -n "s/^$([ "$p" = native ] && echo DIR || echo ODIR)_$r=//p" "$LOG/paths.env")
    [ -f "$d/manifest.json" ]
}

worker() { # slot: node, cpus
    local node=$1 cpus=$2 job r p pin
    pin=(nice -n 19 taskset -c "$cpus")
    [ $NUMA = 1 ] && pin=(nice -n 19 numactl "--cpunodebind=$node" "--membind=$node" taskset -c "$cpus")
    while job=$(take_job); do
        r=${job% *}
        p=${job#* }
        echo "$(date +%T) start $r $p on node $node cpus $cpus"
        BRINGUP_RECORD_TASK=GL.4_${r}_$p BRINGUP_RESULTS_DIR=$LOG/$r "${pin[@]}" "${GG[@]}" --rung "$r" --numerics "$p" \
            >"$LOG/$r/$p.log" 2>&1
        echo $? >"$LOG/$r/$p.rc"
        echo "$(date +%T) end $r $p rc $(cat "$LOG/$r/$p.rc") ($(grep -h '^done in\|^reused' "$LOG/$r/$p.log" | head -n 1))"
        if pass_done "$r" native && pass_done "$r" official && mkdir "$LOG/$r/set.claim" 2>/dev/null; then
            BRINGUP_RECORD_TASK=GL.4_${r}_set BRINGUP_RESULTS_DIR=$LOG/$r "${pin[@]}" "${GG[@]}" --rung "$r" --set \
                >"$LOG/$r/set.log" 2>&1
            echo $? >"$LOG/$r/set.rc"
            echo "$(date +%T) set $r rc $(cat "$LOG/$r/set.rc")"
        fi
    done
}

echo "GL.4 goldens: rungs [$RUNGS] x passes [$PASSES]; logs in $LOG"
t0=$(date +%s)
PIDS=()
k=0
while read -r node cpus; do
    [ $k -ge "$W" ] && break
    worker "$node" "$cpus" &
    PIDS+=($!)
    k=$((k + 1))
done <<<"$SLOTS"
printf '%s\n' "${PIDS[@]}" >"$LOG/workers.pid"
for pid in "${PIDS[@]}"; do
    wait "$pid"
done
t1=$(date +%s)

# ---- summary
fail=0
echo "GL.4 goldens done in $((t1 - t0)) s"
for r in $RUNGS; do
    for p in $PASSES set; do
        f=$LOG/$r/$p.rc
        rcv=$(cat "$f" 2>/dev/null || echo missing)
        line=$(grep -h '^done in\|^reused\|^drift of' "$LOG/$r/$p.log" 2>/dev/null | tail -n 1)
        chunks=$(grep -h '^chunk ' "$LOG/$r/$p.log" 2>/dev/null | awk '{print $(NF-2)}' | tr '\n' ' ')
        echo "  $r $p: rc $rcv ${line:+($line)} ${chunks:+chunk times: $chunks}"
        [ "$rcv" = 0 ] || fail=1
    done
done
if [ $fail -ne 0 ]; then
    echo "GL.4: a pass failed; its log: $LOG/<rung>/<pass>.log (a failed pass leaves <dir>.partial; re-run resumes: a finished golden is reused)" >&2
    exit 1
fi

SYNC=${SYNC:-auto}
if [ "$SYNC" = auto ]; then
    SYNC=0
    [ -z "${BRINGUP_GOLDEN:-}" ] && [ -z "${BRINGUP_SMOKE_CHUNKS:-}" ] && SYNC=1
fi
if [ "$SYNC" = 1 ]; then
    for r in $RUNGS; do
        nice -n 19 python -m models.demos.common.bringup.reference.golden sync --spec "$SPEC" --rung "$r" \
            >>"$LOG/$r/set.log" 2>&1
        echo "  sync $r rc $? (shared copy -> node-local mirror)"
    done
fi

echo
echo "Copy back to the Galaxy (the goldens and their drift files; rsync -a keeps the mtimes mirror.json lists):"
DIRS=""
for r in $RUNGS; do
    d=$(sed -n "s/^DIR_$r=//p" "$LOG/paths.env")
    o=$(sed -n "s/^ODIR_$r=//p" "$LOG/paths.env")
    echo "  $d  ($(du -sh "$d" 2>/dev/null | cut -f1))"
    echo "  $o  ($(du -sh "$o" 2>/dev/null | cut -f1))"
    DIRS="$DIRS $d $o"
done
GALAXY_GOLDEN=/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/golden_full/galaxy_8x4
echo "  from this machine (GALAXY = the Galaxy host; its shared golden root is the spec's paths.golden):"
echo "    rsync -a --info=progress2$DIRS \${GALAXY}:$GALAXY_GOLDEN/"
echo "  then on the Galaxy, in the repo (verifies each golden and fills the node-local mirror, F260):"
for r in $RUNGS; do
    echo "    PYTHONPATH=\$PWD python -m models.demos.common.bringup.reference.golden sync --spec $SPEC --rung $r"
done
echo "  (logs and per-pass timings: $LOG)"
