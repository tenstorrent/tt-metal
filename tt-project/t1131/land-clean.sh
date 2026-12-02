#!/bin/bash
# land-clean.sh: the one mechanical step left of t1131. Run it from a worker run (the push gate reads checks.json in
# $TTP_RUN_DIR) once chain j5 (blx04 job 129, label lx.clean, the cleanup c40ae99126ee on the fix) has ended.
# It checks that the cleanup's two records are full attention at HiFi2 and the same bytes as the fix's (job 123,
# label lx.fix), then pushes branch ...-hedgehog-clean-land (c40ae99126ee rebased onto the shift: 8b988449e157;
# the shift touches none of the cleanup's files and the driver passes its video shift, so job 129 stands for it).
# Exit 0: push started (marker printed) or ltx-rt already has it. 2: worktree not clean. 3: ltx-rt moved in the
# cleanup's files or the rebase conflicts. 4: records missing, not dense HiFi2 or not the fix's bytes (judge, do
# not push). 5: checks or push refused. 6: no $TTP_RUN_DIR.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; WT=$P/tt-project/worktrees/t1131; TTP=$P/tt-project/harness/bin/ttp
B=ttp/t1131-lightx2v-on-ltx-rt-against-main-hedgehog-clean-land
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
$P/python_env/bin/python3 - <<'PY' || exit 4
import json, sys
from pathlib import Path
R = Path("/home/smarton/fasth3/data/t1131/out")
bad = []
for name in ("lx-ex4s-10-f4-a-s44", "lx-ex4-10-f4-a-s42"):
    try:
        c, f = (json.loads((R / label / f"{name}.json").read_text()) for label in ("lx.clean", "lx.fix"))
    except OSError as e:
        bad.append(f"{name}: {e}")
        continue
    print(name, {k: c.get(k) for k in ("job", "commit", "pattern_ran", "sdpa_matmul_fidelity_built", "arm_env", "load_env", "latent_sha256", "crc32", "audio_sha256")})
    if not str(c.get("commit", "")).startswith("c40ae99126ee") or c.get("pattern_ran") != "dddd" or str(c.get("sdpa_matmul_fidelity_built")).lower() not in ("none", "hifi2") or c.get("arm_env") or c.get("load_env"):
        bad.append(f"{name}: not the cleanup head at its defaults, dense at HiFi2")
    for k in ("noise_sha256", "latent_sha256", "crc32", "audio_sha256"):
        if c.get(k) is None or c.get(k) != f.get(k):
            bad.append(f"{name}: {k} differs: clean {c.get(k)} fix {f.get(k)}")
print("\n".join(bad) if bad else "the cleanup's two clips are the fix's bytes (latent, picture, sound)")
sys.exit(1 if bad else 0)
PY
cd $WT || exit 2
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the worktree has uncommitted changes"; exit 2; }
git checkout -q $B || exit 2
timeout 120 git fetch -q origin ltx-rt || { echo "fetch failed"; exit 5; }
tip=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor HEAD $tip && { echo "already on ltx-rt: $tip contains $(git rev-parse HEAD)"; exit 0; }
if [ "$tip" != "$(git rev-parse HEAD~1)" ]; then
  git diff --quiet HEAD~1 $tip -- $(git diff --name-only HEAD~1 HEAD) || { echo "ltx-rt moved to $tip in the cleanup's files: rebase by hand and judge"; exit 3; }
  git rebase -q $tip || { git rebase --abort; echo "rebase onto $tip conflicts"; exit 3; }
fi
$TTP checks --target origin/ltx-rt 2>&1 | tail -3; [ ${PIPESTATUS[0]} = 0 ] || exit 5
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -8
[ $rc = 0 ] && echo "$out" | grep -q '^marker: ' || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
