# Task #1227 notes (LightX2V reference clip with two anchored pictures goes dark in the middle)

State at 05:37 PST 2026-12-03 (run 4483). No code change on the branch yet (head 51a4e808fa4c = origin/ltx-rt).

## Answered so far
- serving-read: by git a 12-02 serving job could not carry two anchored pictures without a caller reference:
  `H3_ANCHORED_REFS = False` at sulphur `ltx_server/config.py:443` in b0f2ea6bd, 3d56a2087, aa952f0d1, 53b0d6c93 (no env
  override, never True in any commit); anchors are added only inside `if refs:` in `_prep_h3` (`ltx_server/worker.py`
  about 3899-3930). A locally edited box cannot be ruled out from git: asked in note b42aff75227fa67e to sulphur.
- kept-records (`/home/smarton/fasth3/private/lx-ref-dark/meas/kept.jsonl`, tool `tt-project/t1227/luma1227.py`):
  job 411 lossless frames: frame 0 mean Y 121.99, lowest 64.74 at frame 69 (0.531 x), 124 frames under 0.85 x (frames
  10-133), last frame 121.67; its served export the same. Task 1115's ten lx-* clips (all carry a plain reference
  picture): 0 frames under 0.85 x in every one (lowest 0.935 x).
- By eye (stills of job 411): the same scene throughout, lit darker in the middle, bright again at both anchors.

## In flight
- blx04 job 426, chain `lxd` (`tt-project/t1227/chain1227.sh lxd lxd a-d,pa-d,x2a-d,a-s,fa-d pa-s 2`), submitted 05:31 PST
  behind jobs 420-425. One model load, seed 44, same noise as job 411:
  - a-d: job 411's request again (control; latent sha should be d0f7104421161e2d, and dark)
  - pa-d: the plain sheet picture ahead of the two anchors (task 1115's a2 layout), every forward dense, noise held
  - x2a-d: anchors only on the ex2 pictures
  - a-s: anchors only, ddss
  - fa-d: the first picture also as a plain reference (re-pack candidate)
  - pa-s (optional): plain + anchors, ddss
- detached `postb` (`wait-post1227.sh lxd`): when the chain ends, `post1227.sh` exports each clip with the served
  recipe, measures lossless + export (`meas/lxd.jsonl`), builds pairs against the control (`clips/pair-<token>.mp4`),
  stills (`look/`) and `meas/first.jsonl` under `/home/smarton/fasth3/private/lx-ref-dark/`, then commits the chain's records.

## Next step
1. `cat tt-project/t1227/lxd.results`; records `/home/smarton/fasth3/data/t1227/out/lxd/lxd-<token>-s44.json`
   (`warnings`, `latent_sha256`, `luma_first_look`); `meas/lxd.jsonl` (`dark`, `under_0.85`).
2. A failed job: quote its last 20 log lines and first error line. Missing clips: one more chain (at most 5 jobs and
   30 box-minutes in total for the task; job 426 is the first).
3. Read the stills and pairs, write the page under `/home/smarton/fasth3/private/lx-ref-dark/`, name the arm that removes the darkening.
4. Fix (smallest: refuse or re-pack an anchors-only request in `references.prepare_references`) + a CPU test failing on
   51a4e808fa4c, one device check on the head, `ttp checks --target origin/ltx-rt`, the ponytail review, no push.
5. Note to sulphur with the arm results (reply to b42aff75227fa67e), `ttp obligation receipt o413`, result.json with lines W J A F S X.
Ledger entry 7171 (the data folder `/home/smarton/fasth3/data/t1227`) stays open until 2026-12-10.
