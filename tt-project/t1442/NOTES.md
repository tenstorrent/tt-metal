# Task 1442: ErosMax 50-step file under the LightX2V and HyperFlow step adapters, stream request

Read this first on a wake. Times are PST.

## State at 10:35 PST 12-07 (run 5240)
- Rule: `/home/smarton/fasth3/private/eros-adapters/RULE.txt` (written 09:02 PST before any render, sha256 11f8399d...),
  dated addenda in `ADDENDA.txt` beside it (arm definitions, pulse tool, dip reading, motion row).
- Builds: no 12-02 build of v1n + adapter survives on blx04. Rebuilt by task 1123's recipe:
  `hybrid1442.sh` wrote `/home/smarton/fasth3/data/t1442/h3-layout/v1n` (SOURCE.json: 532 tensors from the file, 102
  unfolded, time embedder from base H3, 51 AdaLN linears refit, worst relative error 8.0e-04) and the cache folder
  `dit_cache-v1n`; the first device job of each adapter converts and writes its leaf (about 63 G each).
- Files (sha256, size): `/home/smarton/fasth3/private/eros-adapters/FILES.txt` (v1n a4c8fcef..., v1t 204b9a5d...,
  LightX2V 97b77570..., HyperFlow 9297f450...).
- Tree and export: tree 74d30a3909cd, build worktree t1140-land at e73131f2687c, raw export x264 veryfast crf 17
  mbtree=0: the same as task 1422, so its S clips (`srv-ex4fl-10-f4-eu-s{44,42,43}`) and 49-forward clips
  (`v1n-ex4fl-10-f49-eu-s{44,42,43}`) under `/home/smarton/fasth3/data/t1422/out` are reused, not rendered again.
- Chains (detached, each `chain1442.sh <name> <label> <plan> - 3`; state in `<name>.state`, end code in `<name>.done`):
  - cL: arm L. Job 605 (10:15-10:25 PST) converted and wrote the LightX2V leaf (63 G, 535 entries, `cache_dict.json`
    present) and used its whole clock on it (state read + adapter merge 219 s, convert 148 s, write 135 s): no clip,
    `failed exit 7` = the planned clock end, as task 1123's leaf jobs 299 and 320 on 12-02. `cL.2` renders the clips;
    the gate holds its submit while a job of this task waits in line.
  - cH: arm H. Job 607 (started 10:29 PST) converts and writes the HyperFlow leaf: expect exit 7 and no clip, then
    `cH.2`. Check after it: `ls /home/smarton/fasth3/data/t1442/dit_cache-v1n/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16 | wc -l`
    says 535 and `cache_dict.json` is there. If not, the write was cut: the next job converts again (never a longer
    timeout; say so in a note).
  - cLo: arm Lo, job 608 (next in line after 607; reads the LightX2V leaf, so Lo's clips come first).
  A job that exits 7 hit its planned clock end: the chain submits one more job for the rest.
- Submit gate (coordinator's update of 09:57 PST, message id 3774, HyperFlow Flash first): `blx04-submit.sh` calls
  `gate1442.sh` under a flock before each submit: none while a `flash` job waits in line, none while a job of this
  task waits in line. This is the one change to the template copy beyond names. Later jobs of mine wait longer for it.
- Post step: `postwatch1442.sh` (detached, `postwatch1442.rc` in the run folder) runs `post1442.sh` when a new
  complete clip or a chain end shows: exports, diff videos, measures, crops, pairs, pulse rows, then `table1442.py`
  writes `TABLE.txt`, `ROWS-<arm>.txt`, `VERDICT.txt`, `table.json` under `/home/smarton/fasth3/private/eros-adapters`.
- Wait probe: `probe1442.sh`.
- Cards: `CARD.md` (10Eros-Max, HyperFlow, LightX2V cards read 10:21 PST; each difference is an arm or has a reason).
- Post step test: `/home/smarton/fasth3/data/t1442/tmp/posttest` holds a scratch copy of the post step run on task
  1422's arm-O clip under the name Lo (a stand-in, not a result): remove the folder when done.

## Next step on a wake
1. `head -c 3000 /home/smarton/fasth3/private/eros-adapters/log/post.log` (FAILED lines), chain `.results` files.
2. Looks first: `crops/s<seed>-{sign,leaves,fur,eyes,head}.jpg`, `clips/<name>-diff.mp4`, `look/s<seed>-diffmean.jpg`,
   `pairs/S-vs-<arm>-s<seed>.mp4`. Then the rows: `ROWS-<arm>.txt`, check the start-noise line says "same".
3. One `ttp note "ROWS eros-adapters <arm>"` per finished arm; `touch log/judged-<chain>` (and `log/judged-all` at the end).
4. Job 3 (motion scene, background-stability row, largest frame step) only for an arm that holds R1-R7; VBench through
   `fasth3-score` only for a holding arm.
5. Times: `fasth3_ab.py` reconcile on `out/<label>/renders.jsonl`; gap to 8.0 s.
6. `ttp obligation progress o569` every 2 h; `ttp obligation receipt o569` once the answer is checked.

## What a holding arm would need in serving (read only, github/main e2d0acf24)
- LightX2V arm: serving's hidden twin `h3-10eros-max-nt-lx` (test key 'ntlx'; 'accmm' for the accurate twin) already
  loads the single v1n file + LightX2V x1.0, shifts 6/3, 4 forwards. It is "never for a stream clip" today. Our base is
  the hybrid folder; whether the single-file route gives the same rows is not known (a follow-up arm).
- HyperFlow arm: needs the hybrid folder (the tree refuses HyperFlow on a single transformer file).
