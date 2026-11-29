# t997: land Sol by default for Mystic text and image 4-step jobs, then the 8-step and Turbo cells that pass (#979 rows 2-7)

Continues #979 (read tt-project/t979/NOTES.md, section 'Run 3555'). Order o93. Push branch ltx-rt. Times PST.

## Run 3562 (from 17:09 PST 11-28)

- Stage A head: 84678d5361b1d440baa2cf4ae11e1be09e70efaf on 82a371afa76 (origin/ltx-rt tip at 17:16), task branch
  `ttp/t997-continue-land-sol-by-default-for-mystic-` (code commits only: b44f745ba50 text 4, 84678d5361b image 4;
  +6/-2 lines). Host tests 254 passed; on the base's policy.py the new rows fail (2 failed: text-4-243, image-4-243).
  `ttp checks --target origin/ltx-rt` rc 0 on 84678d5361b1. Lean-code lane (opus): pass, one note (every keyframe job is
  'image', also last-frame and first-and-last-frame jobs); state/runs/3562/ponytail.json.
- Mystic file as judged: /home/sulphur/models/v1/v1tm.safetensors 40222982784 bytes, 2026-11-26 23:43 UTC (0.75 fuse).
- Stage A device job: blx04 job 233 (17:21 PST), chain `chain997a` (tt-project/t997/chain997.sh a <sha> a; plan
  land-a.plan: default arm on mystic-t2v-10s-4, mystic-i2v-10s-4, mystic-r2v-10s-4, mystic-r2v-10s-8, mystic-t2v-10s-8,
  mystic-i2v-10s-8, one seed each, exported). Output /home/smarton/fasth3/data/t979/out-land-84678d5361b1/.
  Proof: `python_env/bin/python tt-project/t997/proof997.py /home/smarton/fasth3/data/t979/out-land-84678d5361b1
  mystic-t2v-10s-4=sol mystic-i2v-10s-4=sol mystic-r2v-10s-4=sol mystic-r2v-10s-8=dense mystic-t2v-10s-8=dense
  mystic-i2v-10s-8=dense` (sparse forwards and md5 of mp4 and audio against #979's Sol or dense arm; exit 0 = pass).
- Stage B scoring: #979's after979.sh was stopped at 15:53 PST when #979 handed off done (54 score lines left).
  Restarted 17:11 PST detached under run 3562 (`after979`); done when /home/smarton/fasth3/data/t979/post.done exists
  (table post/vbsum.txt). A `done` hand-off stops it again: hand off `waiting` on it while it runs.
- Step 0: sulphur asked (note c0a09fa33e9f5530, delivered) whether F3 serves Mystic 4-step reference jobs with a video
  or audio reference. No answer yet. sulphur's worker.py builds video and audio references (lines 936-942), so a yes
  is likely. Narrowing needs the reference types passed down to `_denoise`: its `condition_spec` holds only
  (modality, rows), where an image and a video reference are both 'video'.
- Stage B plan: per passing cell one commit (table row + test row), the `job_kind` host test (pattern:
  test_trace_release_minimax_h3.py:79), checks, lane, one blx04 job (label b: land-b.plan, land-b.stem), push.
  A Turbo row needs the v1t file: a second model load. One job holds one load: ask the coordinator for a third job or
  land the Turbo row on the Mystic job's proof of the shared code path plus its host test row.
- 17:26 PST: job 233 ended 0 (6 clips, about 5 min of device time). proof997.py: pass, saved as
  /home/smarton/fasth3/data/t979/land-proof-84678d5361b1.txt. No switch set: mystic-t2v-10s-4, mystic-i2v-10s-4 and
  mystic-r2v-10s-4 each ran 1 sparse step (`ddds`; 8.90, 9.28, 9.34 s); mystic-r2v-10s-8, mystic-t2v-10s-8 and
  mystic-i2v-10s-8 ran dense (17.15, 16.56, 17.09 s); mp4 and audio md5 equal to #979's Sol or dense clips of seed 4243.
- 17:27 PST: ltx-rt had moved to d67148c1091 (#932: a Non-Turbo step-cache row in policy.py, +3, and its test line).
  Rebased unchanged (patch ids equal): 62bf0f7aa2d (text 4), bfbf5d7663d7 (image 4). Host tests 254 passed again;
  `ttp checks --target origin/ltx-rt` rerun on bfbf5d7663d7. Job 233 stands for the rebased head: #932's row is keyed
  by the Non-Turbo file and read only for text jobs of a t2va pipeline, none of the six cells. ponytail.json names both
  heads and says the rebased one was not re-reviewed.
- Step 0 design, if sulphur says yes: `_generate_ref2va` knows each reference's kind (`prepared[i].kind`), `_denoise`
  only (modality, rows), where an image and a video are both 'video'. Pass a job kind down through
  `_denoise_and_decode` (e.g. 'reference' when every reference is an image, else a kind with no table row, which runs
  dense), with a host test of that choice. About 10 lines plus the test: smaller than rendering and scoring 2 types x 2
  arms x 3 seeds.
