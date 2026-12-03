# Task #1168 notes (second look at the four speed defaults on the low-step files)

Times are PST, 2026-12-02. Outputs: `/home/smarton/fasth3/private/four-defaults/` (RULE.txt, never rewritten;
TABLE.txt, pages/index.html, pairs/, crops/, clips/). Data: `/home/smarton/fasth3/data/t1168/` (blx04 change
ledger entry 7007, undo `rm -rf /home/smarton/fasth3/data/t1168`). Nothing of task #1150 is re-rendered; no code
change (no_push).

## State (13:35, end of run 4259)

- Step 1 done: 472 G free on /home before prep; `prep1168.sh` built the data folder (tree 9cf21b09f31b, the
  hedgehog start frame, cases). `run1168.sh check` passed for the five arms.
- Two detached jobs of run 4259 are alive (logs and rc files in `tt-project/state/runs/4259/`):
  - `seq` (13:14): `seq1168.sh`, chains a, b, c, d, then the optional e, one job in blx04's line at a time through
    `chain1168.sh` and `blx04-submit.sh` (device lint, `--preemptable`, `-t 600`). Until about 14:00 (maybe 14:30)
    every submit is refused with exit 75 by FastH3's own hold (`state/holds/blx04-brokerfix-1202.hold`); the chain
    retries each minute by itself. Never edit the hold.
  - `own` (13:33): `own1168.sh`, the watcher. For each pair whose two clips exist it builds the pair video, stills,
    method.py numbers, the script proof (proof.json), TABLE.txt and the page, posts the pair's text with
    `ttp notify --severity normal`, and writes `/home/smarton/fasth3/data/t1168/own/told/<pair>`.
- No job of this task has run yet, so no clip, pair or number of its own exists.

## State (15:34, run 4288: a wake with nothing to read yet)

- FastH3's hold on its own blx04 submits ended about 14:30. Chain a's job was submitted at 14:32 as blx04 job 273
  (`v1tm025.oq`, seed 44) and waited an hour in a line of about 9 jobs of FastH3, sulphur and quad; at 15:33 it is
  first in line behind the running job 272. `seq` and `own` of run 4259 are alive (pids 992851 and 2165628).
- The line moves at about 3 minutes a job, so each chain waits about 30 minutes behind the others: a about 15:40,
  b about 16:10, c about 16:40, d about 17:10, the optional e about 17:40; each pair is in the chat by script about
  10 minutes after its second clip. Likely end of the task 18:15, conservative 20:30.
- No clip, pair, still read or note to sulphur yet. The steps under "Next run" are unchanged.

## State (16:10, run 4300: chain a read)

- Chain a ran as blx04 job 273 (14:32 submitted, 15:43 rendered, exit 0): cell mystic8-qkv-s44 has its clip,
  `/home/smarton/fasth3/private/four-defaults/clips/v1tm025.oq-ex4s-10-f8-a-s44.mp4`. Proof ok for pairs
  m8-qkv-s44 and m8-qkv-off-s44 (same start noise 3cf73970d8b8d41b, same weights, prompt, steps, seed, tree; job
  273's `load_switches=` line has QKV hifi2 and the other three at their on values). The watcher posted the pair's
  text at 15:48 (cut by `ttp notify` after 2,000 characters, at a sentence end after the verdict line).
- Result, seed 44: to_qkv alone does nothing on ErosMax + Mystic 8 by RULE.txt (detail -10% / +6% mixed, static
  -2% / +8% no difference, brightness small), +0.03 s a forward (+0.22 s a clip). The four off against to_qkv
  alone: detail +9% / +18% (small), static +16% / -9% (small), +3.64 s a clip. The ends show no GAIN, so there is
  nothing for to_qkv to carry.
- Stills of both pairs read by this run (all six crops each); the reads are in `mkreads1168.py`, TABLE.txt and the
  page; `own/read/m8-qkv-s44` and `own/read/m8-qkv-off-s44` written. By eye: to_qkv alone looks like the four on
  (equally soft); the four off is crisper at frame 120 but its backdrop changes earlier and a flower fades in the
  flower window at frames 124 to 127. Nobody watched motion.
- Chain b is blx04 job 288 (submitted 15:46), third in line at 16:06 behind quad's running job 281 and FastH3's
  286 and 287. Chains c, d and the optional e follow, each behind a line of 6 to 9 jobs: b about 16:35, c about
  17:15, d about 17:55, e about 18:35; likely end of the task 19:15, conservative 21:00.
- Not sent yet: the note to sulphur (one note, once seed 42 is read). `seq` and `own` of run 4259 are alive.

## State (17:40, run 4323: chain b rendered, the chat text shortened)

- Chain b ran as blx04 job 288 (exit 0, 118.1 s, ended 16:29): cell mystic8-on-s42 has its clip,
  `/home/smarton/fasth3/private/four-defaults/clips/v1tm025-ex4s-10-f8-a-s42.mp4`. Its `load_switches=` line names
  none of the four (`H3_SOL_ATTN=0 H3_SOL_DENSE_STEPS=3 H3_SOL_TAU=1.13 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
  MINIMAX_H3_LOWRES_STEPS=0`), so the four ran on. No pair until chain c's clip exists.
- Chain c is blx04 job 300 (submitted 16:30), first in line at 17:34 behind FastH3's running job 299 (task 1123).
  Chains d and e are not submitted yet (one at a time; each waits behind a line of 6 or more jobs).
- `ttp notify` cuts a text over 2,000 characters, and pair m8-qkv-s44's was 3,665. `patch_post1168.py` step 9 now
  makes `tell` write the whole text to `pairs/tell-<pair>.full.txt` and a short one (`short_tell`, at most 1,950
  characters: verdict, numbers, cost, proof, where the rest is) to `pairs/tell-<pair>.txt`, which the watcher posts.
  Tested on m8-qkv-s44 (1,926 characters; that pair's short text was not posted again).
- Likely times: c's pair in the chat about 17:55, d about 18:50, e about 20:00; conservative end 21:30.

## State (19:20, run 4346: chains b, c, d read; the optional e waits in line)

- All four cells have clips from exit-0 jobs with ok proofs: a job 273, b job 288 (16:29), c job 300 (17:45,
  `load_switches=` has all four at their off values), d job 315 (18:36, `MINIMAX_H3_QKV_MM_FIDELITY=hifi2
  MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`, matmul mode balanced, FF-up lofi). The watcher posted m8-s42 at 17:48 and
  v1t-qx-on (with v1t-qx-off's numbers) at 18:40.
- Read by this run (six crops each; reads in `mkreads1168.py`, TABLE.txt, the page; `own/read/` written for
  m8-s42, v1t-qx-on, v1t-qx-off):
  - m8-s42 (Mystic 8, seed 42, four on against four off): detail GAIN (+18% / +15%, hedgehog crisper by eye),
    static regions WORSE by the rule's margin (+81% / +76%: the whole picture drifts and re-frames more in the four
    off; no shimmer inside the 8-frame temporal crops), brightness small; +0.48 s a forward (+3.86 s a clip). Not
    "the gain" by RULE.txt. With seed 44 (no gain) neither seed supports the four off on Mystic 8.
  - v1t-qx-on (ErosMax 8, seed 44, four on against to_qkv + SDPA off): detail small (+9% / +15%; 83% and 150% of
    the four-off detail gain), static small (-9% / +16%; 31% and -64% of the four-off static gain), B 8 grey levels
    darker at frame 120 because its backdrop turns into plant shelves from frame 121 (neither end does that);
    +0.37 s a forward (+2.96 s a clip) against +0.49 s (+3.92 s) for the four off.
  - v1t-qx-off (to_qkv + SDPA off against four off): static GAIN for the four off (-21% / -36%), detail mixed.
  - So: to_qkv + SDPA is no stand-in for the four off on ErosMax 8 (three quarters of the cost, the detail but not
    the static-region gain). Task #1150's to_qkv alone reached 92% / 90% of the static gain for +0.02 s a forward;
    adding SDPA did not keep it on this seed. By frame 120 the arms are different pictures (PSNR 14 to 15 dB), so
    one seed's static numbers move a lot between arms.
- Chain e (optional fifth, seed 42, to_qkv alone on `v1tm025`) is blx04 job 322, submitted 18:38, second in line at
  19:11 behind FastH3's running job 320 and sulphur's 321. Its pairs: m8-qkv-s42 (in the chat by script) and
  m8-qkv-off-s42. `seq` and `own` of run 4259 are alive; the watcher ends once m8-qkv-s42 is told, and the probe
  then wakes the task.
- Not sent yet: the one note to sulphur. Its draft is `note-sulphur-draft.txt` (fill in seed 42's to_qkv line, check
  the length is under 4,000 characters, then send it once). If e fails or never runs, send it without that line and
  say so.

## State (19:55 PST 12-02, run 4355: chain e read, the note sent, the task ends)

- Chain e ran: blx04 job 322, `v1tm025.oq`, seed 42, exit 0, ended 19:32. Its `load_switches=` line names
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2` with the other three at their on values (balanced, lofi, lofi). The watcher
  told the chat pair m8-qkv-s42 at 19:35 and ended; proof ok for m8-qkv-s42 and m8-qkv-off-s42.
- Both seed-42 to_qkv pairs are read (12 crop sheets), the reads are in `mkreads1168.py`, the table and the page
  are rebuilt (commits 671a9795134b and 418a1baee9c8). `patch_post1168.py`: the script's by-the-numbers line no
  longer says a read "is still to be read" under pairs whose read exists.
  - m8-qkv-s42 (to_qkv alone against the four on, seed 42): no gain; detail +1% / +4% (mixed), brightness small,
    static regions WORSE by the rule's margin (text +34%, leaves +63%). The frame-difference images agree (B changes
    more from frame 60 on); the temporal crops are steady in both, so it is the picture drifting and re-framing, not
    shimmer inside 8 frames. PSNR 15.6 dB at frame 120: different pictures by mid-clip. 1.827 against 1.808 s a
    forward (+0.15 s a clip).
  - m8-qkv-off-s42 (the other three on top of to_qkv, seed 42; for information): detail GAIN (+16% / +10%), static
    small (+35% / +8%), 2.290 against 1.827 s a forward (+3.70 s a clip).
- Result for ErosMax + Mystic 8: to_qkv alone helps on neither seed (44: nothing; 42: static worse by the
  numbers); all four off is no gain on either seed (42: sharper, static 81% / 76% worse). For ErosMax 8: to_qkv
  and ring attention off together are no stand-in for all four off (see run 4346).
- What sulphur serves (read-only look at `/home/smarton/sulphur/ltx-server/ltx_server/h3.py`, `BASE_MATMUL_ENV`):
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2` with the other three at their on values, for every 10Eros-Max V1 mode
  (`EROS_V1_FILES`: ErosMax, Mystic, their non-Turbo builds and r2v twins), set per mode at a DiT build.
- The one note to sulphur is sent: inbox id 89c42b9296a0a8c4, sha256 dcb0c15c1775, 3,923 characters stored. Its
  text is `note-sulphur-draft.txt` as it stands. It asks (sulphur's call) to serve the ErosMax + Mystic 8 file
  without `MINIMAX_H3_QKV_MM_FIDELITY=hifi2` and to keep it on ErosMax.
- Data folder `/home/smarton/fasth3/data/t1168` (4.5 G, 4.2 G of it the kernel cache copy `jit`) is kept under
  blx04 ledger entry 7007 (ends 2026-12-09): a second-seed check of to_qkv alone on ErosMax 8 could reuse it.
- Not checked: nobody watched motion; an AI read stills; one scene; one clip an arm; two seeds on Mystic, one on
  ErosMax; no VBench and no background sheet; no timing run (cost is the job records' forwards times 8); audio
  not judged.

## Arms, jobs and pairs

| chain | label | token | arm | cell |
| --- | --- | --- | --- | --- |
| a | v1tm025.oq | ex4s-10-f8-a-s44 | ErosMax + Mystic 8, seed 44, to_qkv hifi2 alone | mystic8-qkv-s44 |
| b | v1tm025 | ex4s-10-f8-a-s42 | ErosMax + Mystic 8, seed 42, the four on | mystic8-on-s42 |
| c | v1tm025.b | ex4s-10-f8-a-s42 | ErosMax + Mystic 8, seed 42, the four off | mystic8-off-s42 |
| d | v1t.oqx | ex4s-10-f8-a-s44 | ErosMax 8, seed 44, to_qkv and SDPA hifi2 together | v1t8-qkv-sdpa-s44 |
| e | v1tm025.oq | ex4s-10-f8-a-s42 | optional fifth: seed 42, to_qkv alone (ran: job 322) | none |

Pairs (`pairs1168.json`, made by `mkpairs1168.py` from task #1150's list plus these):

| pair | A | B | in the chat |
| --- | --- | --- | --- |
| m8-qkv-s44 | #1150's job 223 (four on) | chain a | yes, with m8-qkv-off-s44's numbers |
| m8-qkv-off-s44 | chain a | #1150's job 224 (four off) | inside m8-qkv-s44's text |
| m8-s42 | chain b | chain c | yes |
| v1t-qx-on | #1150's job 227 (four on) | chain d | yes, with v1t-qx-off's numbers |
| v1t-qx-off | chain d | #1150's job 232 (four off) | inside v1t-qx-on's text |
| m8-qkv-s42 | chain b | chain e | yes, when e ran |
| m8-qkv-off-s42 | chain e | chain c | inside m8-qkv-s42's text |

## Scripts

- `post1168.py` is made from `../t1150/post1150.py` by `patch_post1168.py` (rerun it after a change; it renames a
  temp file over post1168.py, which the chain's export step and the watcher call). What it adds: records of both
  tasks, render date (record mtime), box and tree (the job log's `SHA=` line) for each pair, the proof of an arm
  with two switches off (`off_only`), the first-block check of each arm, equal weights / prompt / step schedule /
  seed / tree for this task's pairs, addendum 3 of RULE.txt (under 20 dB at frame 8 = "different pictures":
  numbers only), and the "Second look" sections (each arm's share of the four-off change, cost from the job
  records' forwards times 8).
- `mkreads1168.py`: the by-eye lines (`mine`) and text sections; then `mkpairs1168.py`; then `page1168.sh table`.
- Dry run before any clip existed: task #1150's rows, proof verdicts and page blocks are unchanged; added are the
  header lines, a `rendered:` line per own pair, this task's "not made yet" blocks and the second-look sections.
  Backups of the files as task #1150 left them: `/home/smarton/fasth3/data/t1168/tmp/before/`.

## Next run

Nothing is left for this task. All five chains ran and are read, the note to sulphur is sent, and no process of
the task runs (the watcher ended at 19:35). To rebuild the table and page: `mkreads1168.py`, `mkpairs1168.py`,
`./page1168.sh table`.
