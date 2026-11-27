#!/bin/bash
# t769: once the project's shared exabox connection (harness/bin/fasth3-exabox-conn) is up, fetch runs X and Y, write the speed read-out, link the saved 10 s
# clips, run the frame check and score the clips in ONE VBench process (scoring cap on blx04, user msg 1108).
# CPU and network only: it opens no device and submits no job. Every exabox call goes over the shared connection
# under `timeout`; none opens a connection of its own.
# Safe to rerun: a fetch only adds files, links are redone, scored clips are skipped.
# Launch (from data/t769, so each scored clip counts as a result):
#   ttp detach --resumable --results 'vb/*.log' --idle-ok "waits for the exabox connection, then one scoring process" --step none after769 -- bash <this>
# Dry run on copies (no ssh, no scoring): T769_R=<dir> T769_E=<dir with <run>/out> T769_DRY=1.
# Results: $O/rows.txt (one line per finished step: the wake probe counts them), $O/readout.md (speed),
#          $O/have.txt (what each run holds), $Q/cmp/table.txt (frame check), $O/vbench.txt (VBench).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project/t769; R=${T769_R:-/home/smarton/fasth3/data/t769}; E=${T769_E:-/home/smarton/fasth3/data/exabox}
X=${T769_X:-t769-x-1127T094159}; Y=${T769_Y:-t769-y-1127T095608}
O=$R/readout; Q=$R/q; C=$P/tt-project/harness/bin/fasth3-exabox-conn; F=/data/smarton/fasth3/runs
mkdir -p $O $Q $R/vb $R/tmp
say() { echo "[after769 $(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z')] $*"; }
row() { # a finished step: one line in rows.txt and a progress report (obligation o93)
  say "$*"; echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z') $*" >> $O/rows.txt; sync $O/rows.txt
  case $* in *FAILED*) k=failure;; *) k=result;; esac
  [ "${T769_DRY:-0}" = 1 ] || ttp progress report $k "t769 after769: $*" > /dev/null 2>&1 || true
}
up() { local n=0; until $C up; do n=$((n + 1)); [ $n -lt 2160 ] || return 1; sleep 60; done; } # one local check a minute, up to 36 h

if [ "${T769_DRY:-0}" != 1 ]; then
# 1. the shared connection (only the project's keeper opens it)
up || { row "FAILED: the shared exabox connection did not come up in 36 h, nothing fetched"; exit 75; }
say "shared connection is up"

# 2. fetch. Y may still run: wait for its end up to 40 minutes, then take what it has.
fetch() { # fetch <run>: up to 4 tries, each at most 15 minutes once it has the exabox lock (rsync keeps what it copied)
  local i; mkdir -p $E/$1; for i in 1 2 3 4; do
    up && timeout 2700 ttp lock exabox -- timeout 900 rsync -a --max-size=300m --exclude '*.bundle' --exclude home --exclude tmp \
      -e "ssh $($C opts)" exabox-login:$F/$1/ $E/$1/ > $O/fetch-$1.log 2>&1 && return 0
    say "fetch $1 try $i failed: $(tail -1 $O/fetch-$1.log | cut -c1-200)"; sleep 120
  done; return 1
}
fetch $X || { row "FAILED: fetch of $X failed 4 times: $(tail -1 $O/fetch-$X.log | cut -c1-160)"; exit 1; }
for i in 1 2 3 4 5 6 7 8; do
  timeout 60 $C ssh "cd $F/$Y && { [ -f run.rc ] || ! kill -0 \$(cat driver.pid 2> /dev/null) 2> /dev/null; }" > $O/status-$Y.log 2>&1; rc=$?
  [ $rc = 0 ] && break; say "run Y: status rc=$rc (1 = running, 255 = connection down), try $i"; sleep 300
done
fetch $Y || say "fetch of $Y failed: the read-out uses X alone"
fi

# 3. what each run holds
dirs=()
{ for r in $X $Y; do
    d=$E/$r; [ -d $d/out ] || { echo "$r: not fetched"; continue; }
    echo "$r: run.rc $(tr '\n' ' ' < $d/run.rc 2> /dev/null || echo none), out/complete $([ -e $d/out/complete ] && echo yes || echo NO), $(ls $d/out/*.mp4 2> /dev/null | wc -l) mp4s, job rcs: $(cat $d/job-*.rc 2> /dev/null | tr '\n' ' ')"
    ls $d/out | sed -nE 's/^gen_([a-z0-9]+)_t2v_(ex[0-9]+)_s[0-9]+_f([0-9]+)\.json$/  clips \1 \2 f\3/p; s/^diag_([a-z0-9]+)_f([0-9]+)\.json$/  diag \1 f\2/p' | sort | uniq -c
  done; } > $O/have.txt 2>&1
for r in $X $Y; do [ -d $E/$r/out ] && dirs+=($E/$r/out); done
cat $O/have.txt

# 4. the speed read-out
python3 $T/sum769b.py "${dirs[@]}" > $O/readout.md 2> $O/readout.err || { row "FAILED: sum769b.py: $(tail -1 $O/readout.err | cut -c1-200)"; exit 1; }
row "read-out written: $O/readout.md ($(grep -c 'out/complete yes' $O/have.txt) of 2 runs complete, see $O/have.txt)"

# 5. link the saved 10 s clips as $Q/out_<arm>_f243/t2v_<case>_s<seed>.mp4 and list them in scoring order:
#    per case, base and balanced seed by seed (stage 1), then lofi, then rail (stage 2); only clips with a base clip.
python3 - $Q "${dirs[@]}" > $O/link.log 2>&1 << 'EOF' || { row "FAILED: linking the clips: $(tail -1 $O/link.log | cut -c1-200)"; exit 1; }
import json, os, sys
from pathlib import Path
q, have = Path(sys.argv[1]), {}
for d in map(Path, sys.argv[2:]):
    for f in sorted(d.glob("gen_*_f243.json")):
        r = json.loads(f.read_text())
        if not r.get("mp4"):
            continue
        if not ((d / r["mp4"]).is_file() and (d / r["mp4"]).stat().st_size > 100000):
            print(f"MISSING {d / r['mp4']}")
            continue
        if True:
            case = r["tag"].split("_t2v_")[1].rsplit("_s", 1)[0]
            dst = q / f"out_{r['arm']}_f243" / f"t2v_{case}_s{r['seed']}.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                dst.unlink()
            os.symlink(d / r["mp4"], dst)
            have[r["arm"], case, r["seed"]] = dst
lines = []
for case in sorted({c for _, c, _ in have}):
    seeds = sorted(s for a, c, s in have if a == "base" and c == case)
    for arms in (("base", "balanced"), ("lofi",), ("rail",)):
        lines += [f"{have[a, case, s]} {a}_t2v_{case}_s{s}" for s in seeds for a in arms if (a, case, s) in have]
(q / "clips.txt").write_text("\n".join(lines) + "\n")
print(f"{len(have)} clips linked, {len(lines)} listed for scoring")
EOF
say "$(cat $O/link.log)"
[ -s $Q/clips.txt ] && [ "$(wc -l < $Q/clips.txt)" -ge 2 ] || { row "FAILED: no saved 10 s clip pairs to check (see $O/have.txt)"; exit 1; }

# 6. the frame check (2 threads, niced, a few minutes)
arms=$(ls -d $Q/out_*_f243 | sed -E 's/.*out_(.*)_f243/\1/' | grep -vx base | tr '\n' ' ')
if nice -n 19 $P/python_env/bin/python $T/cmp769.py $Q base $arms > $O/cmp.log 2>&1; then row "frame check written: $Q/cmp/table.txt (strips in $Q/cmp)"
else row "frame check FAILED: $(tail -1 $O/cmp.log | cut -c1-200)"; fi

[ "${T769_DRY:-0}" != 1 ] || { say "dry run: no scoring"; exit 0; }
# 7. VBench: one process over $Q/clips.txt (a line per clip goes to rows.txt), then the summary
bash $T/vb769.sh $Q/clips.txt $O/rows.txt > $O/vb.log 2>&1; rc=$?
PYTHONPATH=$P/tt-project/t707 $P/python_env/bin/python $T/vbsum769.py $R/vb base $arms > $O/vbench.txt 2>&1
row "scoring ended rc=$rc: $O/vbench.txt ($(grep -ls '^VB ' $R/vb/*.log | wc -l) clips scored)"
exit $rc
