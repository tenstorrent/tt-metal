# FastH3 task #1428: fix-evidence page (state at 03:10 PST 12-07, run 5144)

Page: /home/smarton/fasth3/private/fix-evidence/index.html with MANIFEST.json and TABLE.txt (ledger entry #7739).
Built by `python3 tt-project/t1428/build.py` from `tt-project/t1428/faults.py` (the fault list; later updates are
appended sections at its end). Media made by `tt-project/harness/bin/fasth3-cpu python3 tt-project/t1428/mkmedia.py [fault id]`
(extra jobs go in `tt-project/t1428/mkmedia-more.json`). 18 blocks at commit 3f84a7c26b84.

## Done
- Step 1 list note (01:58 PST), page built 02:10 PST, rebuilt 02:48 PST (update of 02:23 PST, user msgs 3613/3618)
  and 03:07 PST (update of 02:45 PST: status 'cause located' for sign-text shimmer and the new block
  'darkening-erosmax', old Eros 'encode' and 'R' rows, owner tasks #1431/#1432, Chili locked-camera clips).
- Obligation o569: progress recorded 01:59, 02:12, 02:50 and 03:10 PST; milestone receipt 'first-page' 03:10 PST.
  The full receipt is owed once the rendered pairs are on the page.

## Waiting: step 2, two blx04 broker jobs (queued since 02:33 PST, behind other tenants)
- chain `hfp4` (pid in hfp4.pid) -> job 503: HyperFlow 4 s start-picture clip, seeds 44/42/43, 'before' arm
  (`H3_SOL_ATTN=1`, `MINIMAX_H3_LOWRES_STEPS=0`) on tree 3170ed33b257. Clips: /home/smarton/fasth3/data/t1428/out/hfp/
  hfp-ex4s-n107-f8-a-s{44,42,43}.*. 'After' = task #1419's /home/smarton/fasth3/data/t1419/out/hfs/hfs-ex4s-n107-f8-a-s*.
  Check in each .json: noise_sha256 291b63a011ae4d3c (s44), 983304346682b242 (s42), 8507da4331f361f4 (s43);
  pattern_ran dddsssss; vae_encoder_dtype float32.
- chain `lxe16` -> job 504: LightX2V 10 s start-picture clip, seeds 44/42/43, 'before' arm (`H3_VAE_ENCODER_BF16=1`).
  Clips: /home/smarton/fasth3/data/t1428/out/lxe16/lxe16-ex4s-n243-f4-a-s*. 'After' = task #1419's out/lxs/lxs-ex4s-n243-f4-a-s*.
  Check: noise 3cf73970d8b8d41b (s44), 8373e3a61427c5c3 (s42), 43ac775f2b95f8c3 (s43); vae_encoder_dtype bfloat16.
- The chain's runtime files (*.log, *.pid, *.state, *.ran, *.done, *.refused) stay untracked on purpose: the chain writes them.
  After a reboot relaunch the same chain (it adopts the job from its .state file):
  `ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash tt-project/t1428/chain1428.sh <name> <label> <plan> -`
  with the arguments in spec-hfp4.txt / spec-lxe16.txt.
- Wait probe: tt-project/t1428/probe1428.sh (exit 0 when both chains ended or died).

## Next step when the probe passes
1. Read `tail -n 5` of hfp4.log and lxe16.log and the jobs' logs (/var/log/tt-device-broker/2026-12-07_103252_503.log,
   ..._103334_504.log); a failed job: quote its last 20 lines and first error line.
2. Check the .json records against the values above.
3. Export both clips of each pair from their .yuv frames (yuv420p 1344x768 24 fps) with one encode, through fasth3-cpu:
   x264 veryfast crf 17 mbtree=0, no filter.
4. Diff videos, diff stills and 2x crops with mkmedia.py (new ids/short names in mkmedia-more.json; 4 s clips use frames 8, 24, 96).
5. Numbers: /home/smarton/chat-run/perframe.py (BOX=100,330,320,240, MARGIN=16, `python -I`) and bgkept.py, read only;
   device seconds from the jobs' own logs. Look at the stills before a number goes on the page.
6. Notes `ROWS fix-evidence hyperflow` and `ROWS fix-evidence darkening`; append a section to faults.py; rebuild; tp-commit;
   rebuild note; `ttp obligation receipt o569 "<evidence>"`; hand off done.
