# t1340: ErosMax sign-text wobble, the pulse at latent-frame starts: latents or VAE decode

Clip: hedgehog ex4 start picture, seed 44, 10 s, 1344x768, ErosMax v1t, one pass 6 Euler (and two passes 8+3 LCM,
one pass 4 Euler for the latent read). One seed, one scene. CPU only, no device job, no tree change (no_push).

## Files

- Rule, written before any clip was opened, never rewritten:
  `/home/smarton/fasth3/private/erosmax-wobble-pulse/RULE-PULSE.txt`
  (sha256 587f2c81a61aa0dce596ac7b6ee082f4923a588c0012f998527b3facba94621d; written 06:54 PST 12-05, its header
  says 07:10 PST).
- Extra test outside the rule, its plan written before it ran: `EXTRA-ENC-STILL.txt` in the same folder
  (sha256 3320828a2aa9a211329c3ffafa36f3d0d8006db616c43ab43b02ddb7372336ac).
- `pulse1340.py latent` -> `latent-change.json` (same folder). `pulse1340.py decode STAGE` -> the test clips under
  `/home/smarton/fasth3/data/t1340/` (ledger entry 7389 on blx04, expires 2026-12-12).
- `chain1340.sh`: stages check, still, own-text, ramp-text, ramp-leaves, own-leaves, each followed by the
  wobble1320.py read into `rows-STAGE.json` in the private folder. A text-only stage has zeros on the leaves
  window and the other way round: ignore that window's row.
- `encstill1340.py` + `extra1340.sh`: the extra test (a still 256x256 crop, encode then decode).
- `verdict1340.py`: the rule applied to the rows, both extras beside it -> `verdict.json`.
- `devread1340.sh`: wobble read of the device's own lossless decode cut to frames 0..118 (`rows-device-own.json`).

## Step 1, latents (done 07:00 PST)

Mean |z[j] - z[j-1]| over the 24 channels at latent-frame starts (j mod 5 in 2, 3, 4), normalized units
(latent RMS on the text cells about 1.20):

| arm | text cells | other still cells | leaves | Q text/others |
| --- | --- | --- | --- | --- |
| one pass 6 Euler | 0.2357 | 0.1845 | 0.2132 | 1.28 |
| two passes 8+3 LCM | 0.2334 | 0.1886 | 0.2182 | 1.24 |
| one pass 4 Euler | 0.2324 | 0.1988 | 0.2158 | 1.17 |

Q is under the rule's 1.5 on every arm. The step depends on the place in the VAE's 5-latent chunk the same way
on every arm and on text, other still cells and leaves (one pass 6, text: into j mod 5 = 0: 0.413, 1: 0.367,
2: 0.299, 3: 0.217, 4: 0.191). A straight line from latent 6 to 36 would need 0.004 a step: 1.4% of the real step.
So the latents of still cells are far from still, and their step looks like the VAE code's own structure.

## Step 2, decodes (running)

Detached at 07:00 PST: `chain1340` (log and rc in `tt-project/state/runs/4845/`). The decode takes only the tiles
that hold the two windows (text: tile rows 1-2, cols 5-6; leaves: rows 1-2, cols 0-1); a stand-in-decoder test
showed picked tiles equal the full stitch on both windows (max diff 0). The check stage passed at 07:08 PST:
the real chunk 0 on the text window equals task 1254's full-frame decode (max diff 0, `check.json`). The cores
16-23 are shared with other tasks' jobs: a tile takes 122 s, so still is 8 tiles (16 min), each of own-text,
ramp-text, ramp-leaves and own-leaves 28 tiles (57 min). `extra1340` and `devread1340` take the task's one CPU
place between the chain's stages.

## Extra tests, outside the rule (their plans are beside the rule file, never rewritten)

1. `EXTRA-ENC-STILL.txt` (written before it ran): frame 70 of the device's lossless clip, 256x256 crop, repeated
   243 times, VAE encode then decode (`encstill1340.py text|leaves`, job `extra1340`). Text done 07:13 PST
   (`enc-still-text.json`), float Y on the sign-text window: latent starts 0.652, plain 0.485, chunk starts 0.680,
   P_enc 0.167, R_enc 1.34; against the clip's P 0.537: S_enc about 0.31 (the plan's figures are the stored-Y ones
   of `rows-enc-still-text.json`: read them from `verdict1340.py`). The still picture's own code steps by
   j mod 5 on the text cells 0.437, 0.386, 0.315, 0.230, 0.188: at latent starts 0.244 = 1.04 of the clip's 0.2357.
   Reading: the latent step on still cells is the VAE code's own structure, not model jitter; the VAE's round trip
   of a perfectly still picture alone flickers 0.485 on plain frames (the clip's device decode: 0.665) and gives
   about 31% of the clip's pulse (encoder in the loop, one frame).
2. `EXTRA-2-LX-STILL.txt` (sha256 e42aef67781c055e627106119eef825cce0af7bd663cec37dd3003d0db00e8db; written about
   07:15 PST, after the first extra's text result was seen and before this one ran; its header says 07:17 PST):
   the same still round trip on LightX2V's frame 70 (`encstill1340.py text lx`, job `extra2-1340`, script
   `extra2-1340.sh`), plus the wobble read of the two lossless device clips -> `enc-still-lx-text.json`,
   `rows-enc-still-lx-text.json`. X_plain and X_latent say how much of ErosMax's excess over LightX2V the VAE makes
   from the picture alone (bands 0.33 / 0.67; not given when the clips differ by under 0.05).

## Detached jobs (run 4845: logs and rc files in `tt-project/state/runs/4845/`)

All resumable, all wait for the task's one CPU place (`fasth3-cpu`), order between waiting jobs is arbitrary.
`chain1340` (still began 07:13 PST; then own-text, ramp-text, ramp-leaves, own-leaves), `extra1340` (read of the
text clip, then leaves), `extra2-1340`, `devread1340` (done 07:13 PST: device decode, frames 0..118, text: latent
starts 1.199, plain 0.650, P 0.549, R 1.84; leaves 1.048 / 0.459 / 0.589 / 2.28). Text rows likely about
09:40 PST (conservative 10:15), ramp-leaves an hour later, own-leaves one more (it can be left out: the device
decode's row gives the leaves' base). Stop a job that is no longer needed with
`ttp detach --stop <name> --why "<text>"`, never by name or pattern.

## Wake of 07:48 PST (run 4865): a tool fix, the extras' reads queued again, the still row

- `extra1340` and `extra2-1340` (run 4845) ended rc 1 at their reads: `wobble1320.py read` divided by zero on the
  leaves window of a clip decoded for the text window only (the window is constant there). The same error would
  have stopped `chain1340` at its own-text read, before ramp-text. Fixed in `tt-project/t1320/wobble1320.py`
  (commit e291d84b2e5a: a window with no change gets `{"F": 0.0, "empty": true}`); the chain starts a fresh python
  for each read, so it picks the fix up with no relaunch.
- The extras' reads are queued again as `extras1340b` (run 4865: log and rc in `tt-project/state/runs/4865/`;
  `NAMES=text bash extra1340.sh && bash extra2-1340.sh`): the yuv files exist, so only the reads run, about 10 s
  each once the task's CPU place is free (after the own-text decode). The leaves part of extra 1 was not run
  and is left out on purpose (an hour of decode for a row no verdict line needs): name it as not run.
- A read takes about 10 s, not 3 min (the 3 min seen earlier was the wait for the CPU place).
- Still row (the rule's STILL clip, stored Y, frames after 24, `rows-still.json`), sign-text window: latent starts
  3.714, plain 3.106, chunk starts 5.905, P +0.608, R 1.20: under the rule's 1.3, so STILL does not count toward
  S_vae. Leaves window: 2.853 / 2.471, P +0.382, R 1.15. A latent held constant is not a still picture to this
  VAE: its decode changes 3.1 a frame on plain frames (the clip's device decode: 0.650). `verdict1340.py` at
  07:50 PST: "not complete: no text row for own, ramp".
- Times: the cores are slower now, 180 s a tile. own-text began 07:31:40 PST (28 tiles: about 08:56 PST), then
  ramp-text (28 tiles): `rows-ramp-text.json` likely about 10:20 PST, conservative 10:45 PST. The chat was told
  about 09:30 PST: the answer slips by about an hour.

## Next step (the wake)

1. `/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B tt-project/t1340/verdict1340.py | cut -c1-230`
   (needs numpy for the second extra): prints the rule's figures (P = L_latent - plain, S = P(test)/P(OWN), S_vae,
   Q = 1.28), the verdict word, the leaves rows, both extras with their bands, and writes `verdict.json` in the
   private folder. If a job failed, read the last 20 lines of its log, fix, relaunch
   (`ttp detach --step none --cores 4 --mem-gb 40 --resumable <name> -- bash tt-project/t1340/<script>`).
2. If ramp-leaves or own-leaves are not done: give the verdict from the text rows, name them as not finished and
   stop the chain (`ttp detach --stop chain1340 --why "text rows are in"`), rather than spend another wake.
   If `rows-enc-still-text.json` or `rows-enc-still-lx-text.json` is missing, read the last 20 lines of
   `tt-project/state/runs/4865/extras1340b.log`; give the extras from the float-Y json files and say so.
3. Write `ANSWER.txt` in the private folder: the verdict word by the rule with its figures; the extras as
   "outside the rule" with the lines their plans fix; the fix candidate with its bound in the 0.329 sum
   (task 1320, `tt-project/t1320/ANSWER.txt`: by frame phase on the served one-pass export, plain 0.209, latent
   starts 0.072, chunk starts 0.050, fade -0.002; VAE side: a temporal filter at latent-frame starts or a change in
   the VAE's temporal upsample, bound 0.072 plus what the plain frames share; latents side: more forwards or two
   passes, measured 0.575 to 0.380). Build nothing. A miss is a proposal with playable pairs, never a pass.
4. `ttp obligation receipt o497 "<evidence>"`, tp-commit the notes, `tp-commit --check`, result.json with
   `message` (at most 25 lines, PST, one seed and one scene, what was not run, no person has watched the clips),
   cells (rule, latent-change, still-latent-decode, ramp-decode, verdict, fix-candidate, sulphur-note),
   `no_push`, and the fix candidate as a follow-up.

## Sulphur

Note 91b12970d2f94f6b sent 07:04 PST: the parts sum of task 1320 (x264 encode 0.120, sharpen 0.022 of the 0.329)
and the tables' folder, as data for its export work.

## Wake of 08:12 PST (run 4874): the under-use alarm, no result yet

- Woken by the under-use alarm, not by a result: `extras1340b` asked for 4 cores and only waited for the task's
  one CPU place. Stopped it and started the same two reads as `extras1340c` with `--idle-ok` and 1 core
  (log and rc in `tt-project/state/runs/4874/`). Where the next step above says `runs/4865/extras1340b.log`,
  read `runs/4874/extras1340c.log`.
- `chain1340` (run 4845) is alive: own-text at 16 of 28 tiles at 08:13 PST, 155-180 s a tile: own-text ends about
  08:50 PST, `rows-ramp-text.json` likely about 10:15 PST (conservative 10:45 PST). No new row since 07:50 PST.
- The next step is unchanged: 'Next step (the wake)' above.

## Wake of 08:18 PST (run 4875): the last steps are now a script in the wait

No result yet: at 08:18 PST the own-text decode was at 20 of 28 tiles (140-180 s a tile), so `rows-own-text.json`
comes about 08:40 PST and `rows-ramp-text.json` about 09:50 PST (conservative 10:30 PST).

The task's budget is nearly spent, so the wake's steps are in `tt-project/t1340/finalize1340.py`, the hand-off's
`on_pass_cmd` (model-free, safe to run twice). Once `rows-ramp-text.json` is there it:
1. waits up to 2 min for the extras' stored-Y reads (`extras1340c.rc`), then runs `verdict1340.py`;
2. if the verdict is "not complete" or "no pulse to split", prints why and exits 1 (a model run wakes: do the
   "Next step (the wake)" list above by hand);
3. else writes `ANSWER.txt` in the private folder (the chat message and the verdict script's print), files the
   receipt for o497 and writes the `done` hand-off (message, cells, follow-ups) to `$TTP_RESULT`. The daemon then
   stops chain1340 (the leaves decodes) with the task.

Tested at 08:24 PST with `finalize1340.py --test DIR` on three made-up verdicts (VAE's share 0.8, 0.5, 0.1): 16
message lines each, the fix candidate and its bound follow the share (0.67 or more: VAE side, bound 0.072 plus what
the plain frames share; between: both, VAE side share x 0.072; 0.33 or less: latents side, two passes 0.575 to
0.380). Extras without their stored-Y rows are given from the float-Y files and named as not finished.

## Wake of 08:40 PST (run 4886): the own-text row is in, the wait is unchanged

- Woken by a task update that carried no text. No change of plan.
- `rows-own-text.json` came at 08:31 PST. OWN (CPU decode of the clip's own latents, sign-text window, stored Y,
  frames after 24): latent starts 1.187, plain 0.633, P +0.554, R 1.87, chunk starts 1.455. The device decode of
  the same frames: 1.199 / 0.650 / P +0.549 / R 1.84, so the CPU decode reproduces the device's pulse (1%; the
  rule's cross-check line is 30%). There is a pulse to split (R 1.87 against the rule's 1.3).
- ramp-text began 08:31:49 PST, 81 s a tile now (4 of 28 at 08:37 PST): `rows-ramp-text.json` likely about
  09:12 PST, conservative 09:45 PST. `verdict1340.py` at 08:41 PST: "not complete: no text row for ramp".
- `extras1340c` (run 4874): the first extra's stored-Y read is done (enc-still text: latent starts 0.692, plain
  0.508, P +0.184, R 1.36, S_enc 0.33); the second extra's three reads wait for the task's CPU place.
- The hand-off is the same wait as 08:18 PST: `finalize1340.py` as `on_pass_cmd` once `rows-ramp-text.json` is there.
