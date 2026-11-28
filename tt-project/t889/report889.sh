#!/bin/bash
# t889: print the e2e numbers of the landing head for the hand-off (read-only).
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889; D=/home/smarton/fasth3/tt-metal/tt-project/t889
H=${E2E_HEAD:-58578fbdb7b2e527dbdc77905028bf569d7eb4c7}  # the head the e2e ran on (the push rebased the worktree: same two commits, new shas)
O=/home/smarton/fasth3/data/t889/out_$(echo $H | cut -c1-11)
echo "head $H; out $O; markers: $(cd $O 2>/dev/null && ls clips.done unit.done complete *.failed 2>/dev/null | tr '\n' ' ')"
python3 - $O <<'PY'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/gen_*.json")):
    r = json.load(open(f)); s = r["steps"]
    print(f"{r['tag']}{' (cold, no timing sample)' if r['cold'] else ''}: wall {r['wall_s']} s, denoise {r['sections'].get('denoising')} s, "
          f"first step {s[0]} s, steady step {1e3 * sum(s[1:]) / len(s[1:]):.1f} ms, sparse op calls {r['sparse_calls']}, load1 {r['load1']}, log {r['log']}")
try: print("summary", json.dumps(json.load(open(sys.argv[1] + "/summary.json"))))
except OSError as e: print("no summary:", e)
PY
echo "job 927 (#857, on 006e48b30d3, dense, same model, length, seeds 1 and 2): steady step 1725.5 ms, first step 1.82 s, denoise 13.92 s, wall 15.95 s"
echo "op tests: $(grep -aE '^=+ .* in [0-9.]+s' $O/unit.log 2>/dev/null | tail -1)"
cat $D/chain889.results 2>/dev/null
