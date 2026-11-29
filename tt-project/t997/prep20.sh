#!/bin/bash
# t997: fixtures and output root of the 20-seed extension of three Mystic 0.25 cells at 8 steps (mystic-i2v-10s-8,
# mystic-i2v-6s-8, mystic-t2v-10s-8), whose 3-seed look found the default worse on 1 pair of 3 (a first result).
# 17 more cases (seeds 4246-4262) from sulphur's bench cases ex1-ex6 (tools/ltx_cases.py, read only), so that with
# the 3 seeds of the re-run each cell has 20 pairs: ex1, ex4, ex5 three each (new prompts), ex2 and ex3 three more, ex6 two more.
# Root: /home/smarton/fasth3/data/t979/x20 (T997_OUT of run997.sh), its dit_cache a link to #979's converted weights.
# CPU only; a rerun changes nothing.
set -euo pipefail
R=/home/smarton/fasth3/data/t979; X=$R/x20; F=$R/fixtures20; G=/home/smarton/fasth3/tt-metal
mkdir -p $X $F
[ -e $X/dit_cache ] || ln -s $R/dit_cache $X/dit_cache
if [ ! -e $F/cases.json ]; then
  (cd /home/smarton/sulphur/ltx-server && PYTHONDONTWRITEBYTECODE=1 $G/python_env/bin/python - $F <<'PY'
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "tools")
import ltx_cases
out, cases = Path(sys.argv[1]), []
order = ("ex1", "ex4", "ex5", "ex2", "ex3", "ex6")
for i in range(17):
    seed, ex = 4246 + i, order[i % 6]
    case = ltx_cases.load(ex)
    (out / ex).mkdir(exist_ok=True)
    paths = {key: str(shutil.copyfile(case[key], out / ex / Path(case[key]).name)) for key in ("sheet", "first")}
    cases.append(dict(paths, seed=seed, ex=ex, sha=case["sha"], video_prompt=case["video_prompt"], h3_prompt=case["h3_prompt"]))
(out / "cases.json.new").write_text(json.dumps(cases, indent=1))
PY
  )
  mv $F/cases.json.new $F/cases.json
fi
$G/python_env/bin/python -I -c "
import json; c = json.load(open('$F/cases.json'))
print('prep20:', len(c), 'cases:', ' '.join(f\"{x['seed']}={x['ex']}\" for x in c))"
