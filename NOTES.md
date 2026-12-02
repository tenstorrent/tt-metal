# Task 1125 NOTES (03:53 PST 12-02, end of run 4134)

Full state: `tt-project/t1125/STATE.md` (project root). No code change on this branch yet (code base 3159993419c8).

## Detached jobs of run 4134 (logs and rc files in tt-project/state/runs/4134/)
| name | what | done when |
|---|---|---|
| r2chain | ComfyUI CPU reference: hedgehog ex4 seed 44 (ends about 05:30-06:15 PST), then text c4 seed 42 (+2.4 h) | r2chain.rc; ref/ex4-s44/done.json, ref/text-c4/done.json |
| twr | six device twins at 448x256, broker job 141 | twr.rc; tt-project/t1125/twr.{log,results,done} |
| pc | proof arms after twr: chains pv (v1t) and pm (m025) | pc.rc; tt-project/t1125/pv.*, pm.* |
| aft-twr | cmp1125.py + look1124.py on the twins once twr.rc exists | aft-twr.rc |
| aft-ref | look1124.py on the hedgehog reference frames + cmp1125.py again | aft-ref.rc |

Data: /home/smarton/fasth3/data/t1125/{ref,out}. Readings: /home/smarton/fasth3/private/turbo-sampler/reference/
(cmp-twr.txt, look-twr.txt, cmp-ref.txt, look-ref.txt, look/). Rule: /home/smarton/fasth3/private/turbo-sampler/RULE.txt.

## Next step, in order
1. `cat reference/cmp-twr.txt reference/look-twr.txt` (small). Twin job failed: quote the last 20 lines of
   out/v1t.r/run.last.log and its first error line. Read by the R2 addition of RULE.txt: forward 1 PCC at or above
   0.99 and arm c's final latent at or above 0.95 = same model and sampler within device arithmetic. An audio
   "scale" far from 1 means the audio mapping in cmp1125.py is off, not the model. Notify the result.
2. aft-ref.rc there: `cat reference/look-ref.txt` (softness and darkening of R2's opening frames), set beside
   /home/smarton/chat-run/hf/page/method-hh.txt; notify. Then crops, strips, pairs and the four-column sheet.
3. pc.rc there: proof arms by RULE.txt part (c): cut and read the crops BEFORE any number of that clip; as served
   today = the front-door clips in /home/smarton/chat-run/hf/row44 (read only). Check each record's warnings,
   pattern_ran, sparse_forwards, refine_forwards, upscale_log.
4. Only if "full attention is cleaner" holds: branch from origin/ltx-rt, take "10eros-max" out of
   policy.SOL_DEFAULT_ON (and its low-res cell out of pm.LOWRES_DEFAULTS), modelled on 81d383b479ef; a test that
   fails on base, `ttp checks --target origin/ltx-rt`, the background-stability row, one device run on the landing
   head, `ttp push --detach`, `ttp note "landed: ..."`, a note to sulphur.
5. Obligations o408, o379, o410, o423: progress at least every 2 h (last 03:42 PST), receipts when the sheet exists.

After every edit under tt-project/t1125/: `tt-project/harness/bin/tp-commit "<message>" <paths>`.
