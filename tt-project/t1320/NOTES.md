# Task #1320 notes (ErosMax sign-text wobble and the chunk-join fix)

State at 05:45 PST 2026-12-05 (run 4815). Read this first; do not redo finished work.

## Done (CPU only, rows in ANSWER.txt)
- rule (RULE-WOBBLE.txt, additions dated; addition 10 = the start-picture job and the float join), saved-read,
  the stream pair old join against new join, both exports, PSNR/PCC, VBench quick dimensions, stills, page.
- ANSWER.txt (written 04:30 PST) holds the answer without the start-picture job. Its lines 40-43 and 49-57
  ("not measured", "Not run in this task ... 1080 G") are out of date once the job below has run: rewrite them.

## What changed for the user's order of msg #3193 (05:12 and 05:32 PST)
- No stop line on the data folder's size: the only disk limit is the submit script's own check. The folder gate
  I had put in chain1320.sh is removed.
- The start-picture device job was submitted at once: blx04 job 737, 05:40 PST, place 1 in line behind job 736
  (another project's). LINE note sent with the expected new data (at most 25 G).
- The final latents of the three hedgehog ex4 seed-44 start-picture clips stay under
  /home/smarton/fasth3/data/t1320/out/v1t/ as <name>.rows.npy until 2026-12-12 (ledger entry 7368). Give their
  exact paths, shapes, dtype and decode arguments in the hand-off (after1320 prints them as "AFTER: latents ...").
  A CPU test of a longer VAE chunk overlap is queued behind this task and decodes them.

## Running (both detached from run 4815; logs and .rc files in tt-project/state/runs/4815/)
1. chain1320: `chain1320.sh chain1320 v1t ex4s-10-f6-eu-s44,ex4s-10-f8-2p-s44,ex4s-10-f4-eu-s44 - 2`
   (T1320_CAP=2 T1320_NEW_G=25). One model load on tree /home/smarton/fasth3/data/t1320/tree-1f60777b73a1
   (ltx-rt tip, new join): the three arms from the same noise as task 1236, each clip kept lossless with its
   final latents, then each arm's latents decoded again with output_type="float" and every chunk decode saved
   (<name>.fparts.f32 + .fparts.index, about 4.1 G an arm). A float decode that does not fit the 530 s deadline
   is left for the chain's second job (at most 2 jobs). Ends by writing tt-project/t1320/chain1320.done (rc).
2. after1320: `after1320.sh` waits for chain1320.done, then per arm: cmp1320.py old (task 1236's .yuv) against
   new (must end CLEAN: cmp-sp.txt, cmp-sp-<k>.json), join1320.py (join-sp.txt, join-sp-<k>.json; writes
   <name>.hnew.yuv, .hold.yuv, .hfloat.yuv, .hfloatnc.yuv), exports raw and sharp into
   /home/smarton/fasth3/data/t1320/export/ (n<k> device new, hn/ho/hf/hc host new/old/float/float without the
   bf16 cast; e<k> = task 1236's old-join clip, exported earlier), rows on both scales (rows-sp.json/.txt and
   rows-sp-y.json/.txt, excess over lx), psnr-sp.json/.txt, clips-sp.sha256. Ends with tt-project/t1320/after.done
   (0 = all steps ran). It deletes nothing.

## Next step (the wake after after1320 ends)
1. Read tt-project/state/runs/4815/after1320.log, cmp-sp.txt (three CLEAN lines), join-sp.txt (JOIN1320 lines:
   share equal and largest difference of host-new against the device clip and host-old against task 1236's clip;
   the three host clips equal outside phases 1..4; float fade against the tree's float join), the latents'
   sha256 (two passes: 7c84733e30954915).
   If the job failed: quote its last 20 log lines and first error line (tt-device-mcp logs -j 737) before a cause.
   If a float decode did not run: rule 10c (float-join cell not runnable, floor from the LightX2V 73 frames;
   one more job for the float decode alone is allowed, no more).
2. Verdict by RULE-WOBBLE.txt, sign text first, lossless and both exports, both scales:
   dF = (F(e<k>) - F(n<k>)) / F(e<k>) (device pair decides); second dF from ho<k> against hn<k>;
   floor: (F(hn<k>) - F(hf<k>)) / F(hn<k>) under 3% = nothing left to gain in the join.
3. Delete the float part files (/home/smarton/fasth3/data/t1320/out/v1t/*.fparts.f32, look first), the jit copy
   and tmp if no later step needs them; keep every <name>.rows.npy, <name>.json and the .yuv clips.
4. Rewrite ANSWER.txt lines 40-43 and 49-57, add the start-picture rows, the who-gets-which-cell lines, the
   one-line reconciliation of the sign-text excess over LightX2V on stored Y (chunk-start jump + join fade +
   frames between the steps + export terms = the excess, residue named), who looked. Update the page
   (/home/smarton/fasth3/private/erosmax-wobble-joins/index.html via page1320.py).
5. `ttp obligation receipt o497 "<evidence>"`, tp-commit, `tp-commit --check`, result.json with the full answer
   in `message` (chat c3897f6), cells, no_push, artifacts, metrics, followups, context gaps.

## Tools
- wobble1320.py (export / read / table / scale), cmp1320.py, psnr1320.py: venv-ref python -I -B through fasth3-cpu.
- join1320.py: `source python_env/bin/activate; fasth3-cpu python -B join1320.py <out dir> <name> --device NEW.yuv
  --old OLD.yuv`; `--selftest <tree root> new|old` checks it against the tree's own join code (passes on
  tree-1f60777b73a1 and on /home/smarton/fasth3/data/t1317/tree-f08d45a1ebf1; needs TMPDIR under the data folder).
- Device rules: blx04 broker only through blx04-submit.sh, 600 s preemptable, never 1200, first in first out.
