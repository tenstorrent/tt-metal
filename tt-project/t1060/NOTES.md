# t1060 notes (row 2: tt-metal main against ltx-rt)

State at 15:10 PST 2026-11-30 (run 3858). Read this first; do not redo finished work.

## Done
- main a98a1131f38ff0f681043e9516672fe3f5332eb7 built in `tt-project/worktrees/t1060-main` (rc 0, 13:38 PST).
  Cell `main-can-run` noted 13:20 PST.
- Rule: `RULE.txt` (c27d08860147) + addendum of 14:08 PST (907e586f34bb), both before any main clip.
- CPU post step `post1060.py` tested on stand-in clips (row 1's hf-served-sol posing as main: test only,
  never report those numbers), `post1060.ready` set, committed in 907e586f34bb.
- blx04 job 713 (hf.1, weights job): exit 7 at 14:11 PST as designed. HyperFlow transformer leaf whole in
  one job (534 tensors, 66,664,931,968 bytes; state 188 s, convert 321 s, save 127 s), cache_dict.json
  present, device closed clean. Stopped: "OutOfTime: text_encoder: 52 s left, its conversion takes about 350 s".
- HyperFlow on main: both clips after 4 jobs (713, 720, 724 exit 7; 726 exit 0 at 14:57 PST). Scored 15:00 PST,
  three `result:` notes sent by the chain. Fur windows matched at 0.988 and 0.95: none placed by hand.
- Run 3858 (15:00-15:10 PST): `post1060.py` now prints main's sigma grid (main's events carry t = 1 - sigma;
  the grid equals row 1's) and the PSNR between ltx-rt's own arms (the yardstick: exact against served dense
  17.2 dB on both seeds). `post1060.py hf` rerun, rc 0. Sheets looked at (an AI look). HyperFlow conclusion
  written in `ROW2-head.txt` (15:05 PST): SAME as ltx-rt, not absent, upstream of ltx-rt's changes; note
  `result: hyperflow-main conclusion` sent; `ttp obligation progress o278` recorded. No receipt yet.
- blx04 job 727 (lx.1, LightX2V weights): exit 7 at 15:06 PST as designed ("OutOfTime: weights written; the
  next job renders"; transformer convert 299.6 s).

## Running
- Chain `chain1060` (detached from run 3850, pid 1414776): `tt-project/t1060/chain1060.sh`.
  State `chain1060.state`, lines `chain1060.results` (PST), log `chain1060.log`; detach log and rc in
  `tt-project/state/runs/3850/chain1060.log|.rc`.
- lx.2 is next (the render of both LightX2V clips). Exit 7 = out of time, the chain resubmits (up to 10 jobs
  a model). Exit 0 = both clips on disk. Then `post1060.py lx` runs from the chain under `fasth3-cpu`, log
  `chain1060.post-lx.log`; each `NOTE: ` line goes out as a `ttp note`; marker `chain1060.lx.posted`.
- The chain exits 0 on a model failure too (it notes `result: <cell>: no clips yet ...` first): look at
  `/home/smarton/fasth3/data/t1060/out/a98a1131f38f-lx/batch/run.last.log` before anything else; quote its
  last 20 lines and first error line.
- Broker status: `tt-device-mcp status -j <id>` (`ttp devq status blx04 <id>` has no such runner).

## Next step (when `chain1060.lx.posted` exists or the chain's rc exists)
1. `tail tt-project/t1060/chain1060.results`; read `chain1060.post-lx.log` and
   `/home/smarton/fasth3/private/fine-noise/row2-main/ROW2.txt` (LightX2V part).
2. A fur window not placed (match score under 0.6 in `windows.json`): look at
   `row2-main/stills/main-lx-c4-s4x-f100-grid.png`, then
   `python -I post1060.py place <clip> <fur x> <fur y> <edge x> <edge y>` and rerun
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1060/post1060.py lx`;
   send the corrected notes.
3. Look at the sheets `row2-main/sheets/lx-s4[23]-{fur,edge}.png` (an AI look, said so).
4. Write the LightX2V conclusion and the overall one (per model: same, weaker or absent; ltx-rt's changes or
   upstream) as a dated section in `ROW2-head.txt` after the HyperFlow one, then `post1060.py tables`.
   `result: ABSENT on main` goes out at once if the rule fires.
5. `ttp note "result: lightx2v-main conclusion | ..."`, then `ttp obligation receipt o278 "<evidence>"`.
6. Commit runtime files with `tp-commit` (message with the Co-Authored-By trailer); `tp-commit --check` clean.
7. Hand off `done` with all four cells, `no_push` set and the chat `message` (the answer itself).

## Reference (seed 42)
- Chili: T 0.447, fur F/A 2.13 / 3.27. ltx-rt HyperFlow at lossless (row 1): exact-dense T 0.267,
  fur 2.88 / 5.81; served-dense T 0.247, fur 2.66 / 5.51; served-default T 0.250, fur 1.90 / 4.11.
- ABSENT rule fires if main's seed-42 T <= 0.447 and fur F <= 2.13 while ltx-rt is above on one of them.
- ltx-rt LightX2V at lossless (row 1): exact-dense s42 T 0.235, fur 2.65 / 5.53; s43 T 0.174, fur 2.77 / 5.74;
  served-dense s42 0.262, 2.68 / 5.78; s43 0.185, 2.93 / 5.47; served-default s42 0.270, 2.91 / 6.15;
  s43 0.196, 2.92 / 5.60. Sigma grid [1.0, 0.94737, 0.85714, 0.66667, 0.0].
- HyperFlow on main (lossless): s42 T 0.254, fur 2.29 / 4.97; s43 T 0.116, fur 2.72 / 5.91. Verdict: same.
