# t1049 notes (Mystic 0.25 build read; strengths 0.20 and 0.15 against Turbo)

Result folder: `/home/smarton/fasth3/private/dense-parity-v1t/mystic-build/`
(BUILD.md, RULES.txt, TABLE.txt, judge.json, shimmer.jsonl, shimser.jsonl, times.json, index.html, clips/, refs/, t1048/;
MYSTIC.txt and look.json are written by the worker after the rows exist).
Own data: `/home/smarton/fasth3/data/t1049/` (w/ = the two test fuses, 40 G each; dit_cache/; out/; tmp/).

## Done
- Step 1 (build read): BUILD.md. Control fuse at 0.25 = the served file byte for byte (05:50 PST 11-30).
- Test fuses: `w/v1tm020.safetensors`, `w/v1tm015.safetensors` (fuse_rows.jsonl).
- RULES.txt written 05:56 PST before any clip (commit 6aecbaf079d); dated remarks under "After the result" only.
- Order of chat message id 1875 (06:00 PST): Chili's 46 job records read (BUILD.md section 4); every clip of ours is
  encoded the /v1 way only (x264 ultrafast crf 20, no sharpen) and compared beside the chat agent's /v1 clips.
- Scripts: drive_t1049.py (the test the device job runs), run1049.sh (one job), chain1049.sh (the chain),
  post1049.py (scoring, rule, page, stills), wait1049.sh (the wait probe).

## Running
- Chain `chain1049`, detached 06:11 PST 11-30 from run 3798:
  `ttp detach --idle-ok "waits on the blx04 broker" chain1049 -- bash tt-project/t1049/chain1049.sh 044720054576`
  Labels in order: s025 (served file, warm cache), s020, s015 (each converts its own cache in its first job;
  the chain scores the label with `post1049.py numbers <label>`, posts the first-look note, then deletes that
  label's cache folder). Jobs: 600 s, preemptable, rank 3 on blx04 (`"1049": 3` in fasth3-blx04-ranks.json).
- Files here: chain1049.state (job ids), chain1049.log, chain1049.results (PST lines), chain1049.labels,
  chain1049.done (the chain's exit code, once it has ended). Job logs:
  `/home/smarton/fasth3/data/t1049/out/044720054576-<label>/batch/run.log`.
- First blx04 job: 625 (s025.1), submitted 06:11 PST.

## What the results mean
- `chain1049.done` = 0: all three labels rendered, scored (4 lines a label in shimmer.jsonl) and caches dropped.
- 14: a test label ended unscored, so its cache was kept and the next label was not started. Score it by hand
  (`tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1049/post1049.py numbers <label>`),
  look at and delete its cache folder by its literal path
  (`/home/smarton/fasth3/data/t1049/dit_cache/minimax-h3/comfy_pruned_v1tm0{20,15}_40222982784_resident_adaln`),
  then relaunch the chain for the labels left: `chain1049.sh 044720054576 "<labels>" <new name>`.
- 99 or `chain1049.safety_stop`: a device fault; read the job log's last 20 lines and first error line first.

## Exact next step (after the chain ends; `tt-project/t1049/wait1049.sh` exits 0)
1. `cat tt-project/t1049/chain1049.results`; TABLE.txt and judge.json in the result folder (equality check first).
2. `fasth3-cpu python -I post1049.py stills` -> sheets under `/home/smarton/fasth3/data/t1049/tmp/stills/`
   (`<strength>-c<case>-s<seed>-{stills,mid,run}.jpg`: rows 0.25, lower strength, Turbo anchor). Read them and write
   `look.json` in the result folder: `{"summary": "...", "pairs": {"s020-c4-s42": "Mystic look kept|weaker|lost; prompt
   elements ...", ...}}` by RULES.txt 6b, marked as an AI look.
3. Write MYSTIC.txt: line 1 `our Mystic 0.25 is built as Chili's: unknown (...); export: /v1 path, x264 ultrafast
   crf 20, no sharpen`; line 2 from judge.json `line2_by_rule` plus the parenthesis (second readings, lost look).
   Then `post1049.py page` again (index.html takes MYSTIC.txt and look.json).
4. `ttp note "result: ..."` with the rows; the rows to sulphur (`ttp note --to sulphur`, ends `[Authored by AI]`).
5. Clean-up: both cache folders gone (chain's drop_cache); the two 40 G test fuses stay only if a strength is
   proposed (say so), else delete them by literal path; remove `"1049": 3` from
   `tt-project/harness/bin/fasth3-blx04-ranks.json` (commit in the harness repo); `tp-commit --check`.
6. `ttp obligation receipt o278 "<evidence>"`; result.json with `message`, `cells` (build-read, s025-control, s020,
   s015), `no_push`.
