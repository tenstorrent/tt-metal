# t1006 notes (Sol on the full-resolution step after the low-res steps; 10Eros-Max v1.0 Turbo 10 s text, 4 forwards)

- Code: ad35e1f20ba on this branch = opt-in `H3_SOL_COUNT_LOWRES=1` (the full-resolution forward counts the low-res
  forwards as Sol-Attn steps, so it runs sparse). This is the commit the A/B ran.
- Landing branch `ttp/t1006-sol-on-the-full-resolution-step-after-th-land` (from origin/ltx-rt 2a13c065d65): ONE
  code commit = the switch plus default-on for exactly `(EROS_MAX_V1_TURBO, 72, 48, 84, 4)`
  (`SOL_COUNT_LOWRES_DEFAULTS`; off switch `H3_SOL_COUNT_LOWRES=0`; the default applies only while
  `MINIMAX_H3_LOWRES_STEPS` is unset). Host tests on it: 320 passed; with origin/ltx-rt's pipeline file the two new
  tests fail (`assert 0 == 3`; `TypeError ... unexpected keyword argument 'sol_first_step'`). Its sha is in the
  last section below. It lands only if the verdict holds.
- Host test runner: `/tmp/t1006-host.sh <ids>` from the tree root (= tt-project/harness/checks/h3-host-tests.sh).

## Device A/B (step 3): done
- blx04 job 259 (19:25-19:27 PST 11-28) failed in 0.4 s on run1006.sh's own guard: I gave the chain an 11-character
  commit and the snapshot folder is named by 12. Fixed (run1006.sh finds the snapshot by prefix, root 08b4fa580f8).
- blx04 job 266 (submitted 19:32, ran about 19:35-19:39 PST, 235 s): exit 0. Output
  /home/smarton/fasth3/data/t1006/out/ad35e1f20ba5-ab/ (results.jsonl, <arm>_s<seed>.mp4 + .audio.npy).
- Warm clips, 5 seeds an arm (sum.txt, table.txt, reconcile.txt in /home/smarton/fasth3/data/t1006/):
  def 5.58 s (5.47-5.71), forwards [0.788, 0.579, 0.580, 1.958]; sol 5.00 s (4.95-5.02), forwards
  [0.779, 0.578, 0.576, 1.463]; full (low-res off) 8.36 s, forwards [1.964, 1.776, 1.777, 1.253].
  Saved: 0.58 s a clip, 0.50 s of it the 4th forward (the rest is the prompt encode, 0.26 against 0.20 s, which this
  change does not touch: a block effect). Gap of sol to 3.7 s: 1.30 s. No compile or capture on timed clips.

## Verdict (step 4): inputs being produced by detached `post1006` (run 3581)
- `tt-project/t1006/post1006.sh ad35e1f20ba5`: fasth3-score list /home/smarton/fasth3/data/t1006/vb.list (logs in
  vb/, on blx04's 4 places, about 50 min from 19:39 PST) beside `verdict1006.sh` (tables, sheet frames, audio,
  bgstab for sol-vs-def, sol-vs-full, def-vs-full), then vbsum.txt, bgsum.txt and the page.
  Rerun by hand if needed: `bash tt-project/t1006/verdict1006.sh /home/smarton/fasth3/data/t1006/out/ad35e1f20ba5-ab`
  (resumes), `python3 tt-project/t1006/vbsum1006.py /home/smarton/fasth3/data/t1006`.
- Audio (audio.txt): sol is level with the default on 5 of 5 seeds after sulphur's export, no clipping; the raw
  near-silent flag is on the same seeds in def, sol and full (camera prompts without speech). Holds.
- Look (img/s<seed>_{overview,half,crop} in /home/smarton/fasth3/private/t1006-sol-fullres/, rows def, sol, full):
  no tile seams, no new kind of artifact; sol is a little softer than def on fine sign lettering (seeds 0, 2, 4:
  more doubled edges), the same on faces, brick, fruit. Both low-res rows are softer than full, as #1001 accepted.
- Still to read: bgsum.txt (rule in /home/smarton/fasth3/private/background-stability/TOOL; seed 0 sol-vs-def
  ratio_own 1.19) and vbsum.txt (sol not LOWER than def). Then write tt-project/t1006/verdict.json
  ({"verdict": ..., "look": ...}), `python3 tt-project/t1006/sheet1006.py html`, tp-commit.

## If the verdict holds (step 5)
1. On the -land branch: `ttp checks --target origin/ltx-rt`; ponytail lane (fresh opus subagent, skill
   /home/smarton/.tt-project/lib/0.2.1713/skills/tt-ponytail-review/SKILL.md) on the exact head, writes
   $TTP_RUN_DIR/ponytail.json.
2. Device run of the default path on the landing head (from the project root):
   `bash tt-project/t1006/prep1006.sh <land sha>` then
   `ttp detach chain1006land --idle-ok "waits on the blx04 broker" -- bash tt-project/t1006/chain1006.sh <land sha12> land`
   (12 characters). Label land runs arm sol first with no switch set (the cold first clip is the default path as
   served) and arm def with H3_SOL_COUNT_LOWRES=0 (the off switch). Results in
   /home/smarton/fasth3/data/t1006/out/<sha12>-land/, chain state tt-project/t1006/chain1006land.*.
3. Size check (`git diff --numstat origin/ltx-rt...HEAD`, 106 added lines), `ttp push --detach` from the -land branch.
4. `ttp note "landed: <sha> ... <PST time>"`; `ttp note --to sulphur` (sha, seconds, off switch, `[Authored by AI]`);
   `tt-project/harness/bin/fasth3-gap-row low-res <saved s against low-res off> <sha> 1006`;
   `ttp obligation receipt o93 "<evidence>"`.
If it does not hold: land nothing (`no_push`), report the numbers and the sheet.

## State
