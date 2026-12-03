# Task #1197 notes (ErosMax full + Mystic 0.25 on LightX2V 4 and HyperFlow 8; then the note to sulphur)

Times are PST. This task continues task #1123's sequence in place: scripts in `tt-project/t1123/`, data in
`/home/smarton/fasth3/data/t1123/`, results in `/home/smarton/fasth3/private/lightx2v-10eros/` (ledger entries #6924,
#6925, #6951 on blx04 cover these folders; no new live change was made).

## RUN 4380 (21:12-21:30 PST 12-02): started, hand-off `waiting`

Done:
- Step 0: `tp-commit --check` listed nothing.
- Read: t1123/NOTES.md, the driver scripts. RULE.txt sha256
  75f31cd75a33591d85031ae39900be99e73cbe75d9d680b6f786796b12fd3cba (never rewritten). TABLE.txt before this task:
  sha256 e14923dab1da447bfff04882dc2eb9ce707d9d3ff420deaa47d7a3a21a22425a, 386 lines (ARM v1nlx at line 237, ARM
  v1nhf at line 302: the model for the two new rows' text; NOT yet read in full, read them at the wake).
- Edits (commit 35e693359e02): CAP 14 -> 19 in seq1123s.sh and chain1123s.sh (13 jobs ran in task #1123; 6 new at
  most); switches TASKNO (notes say task #1197), OBS (orders the 90-tick report writes to), CLIPNOTIFY=0 (no notify a
  clip: this task sends one a row once it is read); lookfollow1123.sh runs the look of the row's own stack
  (`${row%??}`: v1nm025 for v1nm025lx / v1nm025hf).
- Pre-checks at 21:15-21:20: MemAvailable 242-281 G (limit 120); `seq1123s.sh --gate`: room for 63, 126 and 164 G
  (537-544 G free on /home); `fasth3-box-health blx04`: broker up, device not held; `ttp occupancy blx04 --step test`:
  free; the broker's line had 6 jobs waiting (341-346), ours go behind them.
- Launched at 21:17 (all detached from run 4380, files in `tt-project/state/runs/4380/`):
  - `seq1197` (pid 1905444): `env TASKNO=1197 OBS="o408 o423" CLIPNOTIFY=0 bash tt-project/t1123/seq1123s.sh v1nm025`.
    It builds the base folder v1nm025 first (CPU, about 15 min for v1n; chains/hybrid-v1nm025.log/.rc/.pid, build pid
    1925777), then row v1nm025lx (2 jobs), then row v1nm025hf (2 jobs), removes each leaf after its export and the
    base after both. Log: `tt-project/t1123/chains/seq.log`; a row: `chains/<row>.ran|.results|.done|.log|.post.log`.
  - `look1197` (pid 1935862): `lookfollow1123.sh <seq1197.rc> v1nm025lx v1nm025hf`: after each row's chain ends 0 it
    runs `look1123a.py v1nm025` and writes `chains/look-<row>.rc` and `.log`.
  - `wait1197lx` (pid 1936586): `waitjob1123.sh <01:17 PST 12-03> v1nm025lx <seq1197.rc> <look1197.rc>`: ends when
    the look of row v1nm025lx is made or skipped, the follower ended, seq.log is silent for 30 min, or at 01:17.
- No device job submitted by a model; the sequence submits them (0 of 6 so far at the hand-off).

## Next step (the wake after `wait1197lx` ends)

1. `tail -20 tt-project/t1123/chains/seq.log`; `cat chains/v1nm025lx.ran chains/v1nm025lx.results
   chains/look-v1nm025lx.rc`. A first job that ends `failed exit 7` at its time limit after writing the leaf is the
   expected leaf-writing job (jobs 299 and 320 of task #1123), not a failure. Stop condition: a row whose first job
   fails twice for the same reason gets no third try: report it as not runnable with the last 20 log lines and the
   first error line. Jobs so far: count `cat chains/*.ran | sort -u | wc -l` minus 13.
2. If the build failed (chains/hybrid-v1nm025.rc not 0): read chains/hybrid-v1nm025.log, fix, start `seq1197b` the
   same way. If the look was skipped or the sequence went silent: find why in seq.log and the row's log.
3. Row read (step 8 of the spec), for row v1nm025lx when its look is there:
   - Start noise: `clips/index.jsonl` rows `v1nm025lx-ex4s-10-f4-d-s44` and `v1nm025lx-alley-10-f4-d-s6`: their
     `noise_sha256` must equal those of `v1nlx-ex4s-10-f4-d-s44` / `v1nlx-alley-10-f4-d-s6` (hf rows: against v1nhf;
     v1nhf hedgehog video 3cf73970d8b8d41b, audio 2661cf4b2d127018).
   - Look at the sheets myself (Read tool): `crops/adapters/v1nm025-{ex4s,alley}-{A,B,frames}.png`,
     `v1nm025-alley-own.png`; numbers in `numbers-adapters-v1nm025.json` (crop numbers, scene detector, the method's
     lines: frames 0, 8, 24, 120 against the start picture, crops sign text 1150,300,192 and leaves 0,270,192; check
     they are there, else run `/home/smarton/chat-run/method.py` with `python -I`, read only). Pairs in `pairs/`,
     difference videos in `diff/`. Beside: the two ends, the same stack at full steps
     (`/home/smarton/fasth3/private/full-steps/clips/v1nm025-ex4s-10-f49-d-s44.mp4`, `v1nm025-alley-10-f49-d-s6.mp4`;
     copies in `clips/beside/`), and arms v1nlx / v1nhf (their sheets `crops/adapters/v1n-*.png`).
   - Verdict by RULE.txt: clean, not clean (cells named) or unclear. Numbers pick no verdict. Say what I saw and what
     is not checked (nobody watched the clips in motion).
4. TABLE.txt: copy it first (`TABLE.txt.before-1197` in tt-project/t1197/ or the scratch), add `ARM v1nm025lx` (later
   `ARM v1nm025hf`) after ARM v1nhf, modelled on lines 237-386. Carry the build limits of the ErosMax folder (t1123
   NOTES 'base build notes': within about 8e-4 of the file on its own timesteps; with HyperFlow the answer outside the
   8 AdaLN directions is base H3's). Seconds a forward: only what the job logs print (`step_s` in index.jsonl).
5. Page: page1123.py needs the two arms added (dict of jobs and dates at line 30, verdict texts lines 36-37, SHEETS
   line 39, the cards in main() near lines 120-130; pairs: same stack at full steps left, arm right). Rebuild:
   `cd <scratch dir> && tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I
   /home/smarton/fasth3/tt-metal/tt-project/t1123/page1123.py`. Page: `pages/index.html`.
6. One `ttp notify --severity normal` for the row, with the clip paths, the verdict and the pair paths.
7. If row v1nm025hf is not read yet: start `wait1197hf` the same way (`waitjob1123.sh <deadline> v1nm025hf
   <runs/4380/seq1197.rc> <runs/4380/look1197.rc>`, detached with --idle-ok) and hand off `waiting` on its rc.
8. After both rows: check `ls /home/smarton/fasth3/data/t1123/h3-layout /home/smarton/fasth3/data/t1123/dit_cache-v1nm025`
   are gone (the sequence removes them; else remove with literal absolute paths, nothing else); the one note to
   sulphur (`ttp note --to sulphur`, own words, under 4000 characters, ends `[Authored by AI]`): six adapter rows
   (s3m025lx, s3m025hf, v1nlx, v1nhf, v1nm025lx, v1nm025hf) with files, settings, verdicts, which are ready to serve
   (none unless clean), asks nothing of serving during their demo freeze, never asks them to probe or change a box;
   for serving ErosMax with LightX2V the exact route is merging the adapter's 312 targets into the pruned file and
   keeping its table (not built). t1123/FINAL-DRAFT.md has task #1123's wording of the four rows.
9. result.json: `message` (the answer for the chat, no AI tag), table path, page path, the note's id, cells
   erosmax-mystic-8-ex4, erosmax-mystic-4-ex4, erosmax-mystic-8-text, erosmax-mystic-4-text, both-on-s3,
   sulphur-note, `no_push`, and `tp-commit --check` clean.
