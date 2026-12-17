# Task 2071: exabox /data/smarton/fasth3 clean-up (2026-12-17)

Spec: free space on exabox's shared `/data` (ttproject's note 12c73cc4f8828be1). Times here are PST unless a
`Z` follows (exabox logs are UTC; PST = UTC - 8 h). No code change: `no_push`.

## Route and rules that held
- Every exabox call: `timeout N ttp lock exabox -- tt-project/harness/bin/fasth3-exabox-conn ssh '<cmds>' < /dev/null`,
  short. Long work runs on the login node as `nohup setsid` scripts inside `/data/smarton/fasth3` (coordinator
  update 12:23 PST), or on the host in the detached driver.
- t9145, h3-tt-metal, h3-dist: not ours, not touched, not measured. Nothing outside `/data/smarton/fasth3` changed.

## df of /data (`df -k`, KB)
- before, 12:13 PST: total 85,899,345,920; used 82,037,140,224; free 3,862,205,696; 96% (`df -h`: 80T, 77T, 3.6T)
- 20:28:19Z used 81,643,632,384 free 4,255,713,536 (96%)
- 20:32:02Z used 81,411,497,728 free 4,487,848,192 (95%)
- 20:39:16Z used 81,431,412,224 free 4,467,933,696 (95%)
- Others write too, and the server frees space with a delay: df moves both ways. Folder sizes below are du (MiB).

## Removed (script `rm-remote.sh` = exabox `t2071-rm.sh`, log `/data/smarton/fasth3/t2071-rm.log`)
Each: one `find -xdev` pass (no foreign owner, links only inside our folder), no mount, no process cwd or fd,
no Slurm job, then `rm -rf --one-file-system <full path>`.
- dit_cache 298,590 MiB, 20:26:12Z; models 218,338 MiB, 20:26:20Z; t1451 120,958 MiB, 20:28:19Z (12:28 PST).
- Phase 1 continues on exabox (pid 1091145): trees (about 19,547), jit (17,059), cpm-cache (6,878),
  uv-cache (6,096), python_env (3,289), ccache (2,171). Ends with log line `DONE dit_cache models ... ccache`.
- Phase 2 queued behind it there (`t2071-rm2.sh`, one sub-level allowed): t48 (1,258), vbench_env (1,996),
  vbench_cache (891), t772 (26 MB; all 8 files verified on the host). Ends with `DONE t48 vbench_env vbench_cache t772`.

## Result folders (runs, score, t789, t832, t1029, t772, t793)
- Manifest of exabox (size and sha256 of each of 8,331 files, no links): `/home/smarton/fasth3/data/t2071/manifest.*`.
- `compare.py` against the host by size and sha256: `cmp.matched.tsv` (on the host already: remote path, size,
  sha256, local path), `cmp.unmatched.txt` (only on exabox: 1,257 files, about 3.0 GB: runs 484 files 973 MB,
  score 435 / 36 MB, t1029 7 / 102 MB, t789 195 / 1,201 MB, t832 132 / 675 MB, t793 4 / 13 MB).
- The unmatched files are copied to `/home/smarton/fasth3/data/exabox-keep/` (ledger #11481, expires in 14 d),
  about 0.66 MB/s, so about 75 min; `verify.py` checks each by size and sha256 and writes `copied.tsv`.

## Detached driver (`driver.sh`, log `/home/smarton/fasth3/data/t2071/driver.log`)
copy in chunks -> verify -> wait for the two DONE lines above -> phase 3 on exabox
(`t2071-rm2.sh score runs t789 t832 t1029 t1424/in`, DONE line `DONE score ...`) -> `final.txt` (removal log,
df, listing) -> removes my helper files on exabox (the removal log stays). It stops at the first failure;
rerun the same `ttp detach` line to resume.

## Kept on exabox
bin (toolkit), nodes (pre-check files), uv-python (107 MiB: `fh-score-env.sh` needs it to rebuild the scoring
env), t778 (65), t417 (39), t793 (13 MB, not a copy), t1424 logs, t1110, t160, t482, t496, score-nodes, small
loose files, `t2071-rm.log`.

## Ledger
closed #8180, #8456 (t1451); added #11481 (blx04, exabox-keep).
To do after the driver: close #7943 (trees/t1451) and #7750 (t1424 packed trees); edit #6362 (t778) and #6401
(t800 toolkit; trees/t800a and jit caches gone) `--what` to what is left. #6438, #8455, #8867, #7950, #7984,
#8074 stay. Sulphur's entries are not ours.

## Notes sent to ttproject on 12c73cc4f8828be1
first 6e5b9ae9e5392b48, second (t1451 gone) 5fecb7a12388ebcc. Last one: to do.

## Wake checklist (when the driver's rc file exists)
1. `tail -5 /home/smarton/fasth3/data/t2071/driver.log`; rc 0 and `driver done`? Else read the failing step,
   fix, rerun the detach line (it resumes).
2. `grep -E 'RM |NOT REMOVED|SKIP' /home/smarton/fasth3/data/t2071/final.txt`: every RM `rc=0 left=no`.
   A folder not removed: say why, leave it.
3. Ledger steps above. `tt-project/exabox/STAGED.md` note block: match it to what was removed; commit.
4. Last reply: `ttp note --reply 12c73cc4f8828be1 "... [Authored by AI]"`: removed folders with sizes, kept and
   why, df before and after, du against df.
5. result.json: table (folder, size before, action, reason), GB freed, note ids, `copied.tsv` and
   `cmp.matched.tsv`, ledger ids, `no_push`, follow-up or statement: exabox staging (weights, caches, trees,
   device env, scoring env via `exabox/score-stage.sh cache` then `env`) must be redone before the next exabox job.
