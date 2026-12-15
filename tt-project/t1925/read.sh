#!/bin/bash
# one compact read of every lane's result (run from the worktree root)
D=tt-project/t1916; R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7522
for f in chain5 lane2 lane3; do printf '%s rc=%s | ' $f "$(cat $R/t1916-$f.rc 2>/dev/null || echo running)"; tail -n 1 $R/t1916-$f.log | cut -c1-160; done
grep -h '^CELL\|^CLIP' $D/proof.log $D/proof91.log $D/proof3.log 2>/dev/null | cut -c1-110
grep -h -o 'JIT cache stats[^"]*' $D/rows/lxvs91.jsonl 2>/dev/null | cut -c1-80
ls $D/broker/*.job 2>/dev/null | tr '\n' ' '; echo
[ -f $D/rows/sec.jsonl ] && python3 -I - $D/rows/sec.jsonl <<'PY'
import json, sys
for l in open(sys.argv[1]):
    try: r = json.loads(l)
    except ValueError: continue
    print({k: (v[:16] if isinstance(v, str) else v) for k, v in r.items()
           if k in ("arm", "i", "idx", "clip", "wall_s", "prep_s", "denoise_s", "sha", "load1", "aiclk", "clean", "first", "plan_cut", "frames", "pad_s", "to_8s")})
PY
