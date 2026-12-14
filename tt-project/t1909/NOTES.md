# t1909 state (kept here so the worktree head stays the checked head 3571d6fd2ac3)

Worktree NOTES.md has the plan and the state up to 11:15 PST 12-14. Since then (run 7468):

- 11:16 PST: ponytail lane (opus subagent) on bd1364aa100a: pass, no findings
  (state/runs/7468/ponytail.json). `ttp slop --diff c1386094baad..HEAD`: "models: magic +5" (the five block sizes).
- 11:17 PST: `ttp checks` started detached on head 3571d6fd2ac3 (state/runs/7468/t1909-checks.log, .rc).
- 11:17 PST: the one device job is started detached: `ttp detach t1909-job ... bash tt-project/t1909/wait-send.sh`
  (log and rc: state/runs/7468/t1909-job.log, t1909-job.rc). It reads the broker once a minute and sends tag proj1
  through the kit's send.sh once no job of tasks 1908, 1891 or 1895 runs or waits and the broker holds no reset.
  At 11:16 PST job 294 of task 1891 ran and job 297 of task 1908 waited.
  rc of the detach: send.sh's (0 done, 7 stopped on time: send the same tag again, it resumes at the next case;
  75 box never free within 3 h or 55 min without an end: probe and collect later with
  `send.sh probe|collect yyz2-d30u08 1909 proj1`).
- Order 6021 (Flash's factored linear layers) does not touch this task.

Next step once t1909-job.rc exists:
1. `tail -n 30 state/runs/7468/t1909-job.log`; the job's log is on the box in
   /mnt/raid/smarton/fasth3-d30u08/t1909/out/proj1/run-*.log.
2. `ssh yyz2-d30u08 cat /mnt/raid/smarton/fasth3-d30u08/t1909/out/proj1/loc.jsonl > tt-project/t1909/proj1.loc.jsonl`
   then `python3 tt-project/t1909/rows1909.py tt-project/t1909/proj1.loc.jsonl` (short table: AB after/before per
   case, OWN per arm, SAVED against task 1892's bytes, RUN ops and configurations).
3. Notes: `ttp note --reply 81cd187f30873517 ...` and `ttp note "ROWS encoder proj candidate: ..."`.
4. tp-commit the rows; result.json (no_push; self_check: the new test fails on the base's encoder with
   `['linear', 'minimal_matmul']`, test_policy_minimax_h3.py:626, run by box/dry1909.sh unitbase).
   Keep new notes in this folder: a new commit in the worktree needs `ttp checks` again.

## Result (run 7500, 12:25 PST 12-14)

Device job: tag proj1, broker job 317 on yyz2-d30u08, sent 12:15 PST, rc 0, 81 s, commit bd1364aa100a, F=1,
FABRIC_1D_RING, default fabric payload 4352 B, l1_small 32768, trace region 671088640. Rows: `proj1.loc.jsonl`
(sha256 dcf5fe7de80c..., same as the box's copy); table: `python3 rows1909.py proj1.loc.jsonl`.

| Case | Own rows (padded) | Own-length op at proj, before -> after | Fixed vs own before | after |
|---|---|---|---|---|
| randn60800 | 76 (96) | ttnn.linear -> minimal_matmul [1,96,2048] | ch1 proj 4/2432 max 0.0078125, mean 96/2432 max 6.97e-4, logvar 96/2432 max 4.17e-4 | equal |
| randn60801 | 77 (96) | ttnn.linear -> minimal_matmul [1,96,2048] | ch1 proj 3/2464 max 0.0078125, mean 96/2464 max 6.45e-4, logvar 96/2464 max 7.43e-4 | equal |
| randn800 | 1 (32) | ttnn.linear -> minimal_matmul [1,32,2048] | equal | equal |
| randn60000 | 75 (96) | ttnn.linear -> minimal_matmul [1,96,2048] | equal | equal |
| voice.wav 204000 | 255 (256) | minimal_matmul [1,256,2048] both | equal | equal |

- Fixed shape: minimal_matmul [1,608,2048], MinimalMatmulConfig(8, 8, 2, subblock 2x2, grid 11-10) in all 10 runs;
  after = before in every case. Own length after = before in the three controls; at 60800 and 60801 it moves by
  exactly the before gap and equals task 1892's fixed-shape bytes.
- Program identity: only the count of new program-cache entries around the op (no hash). minimal_matmul: 1 at
  padded 608 (first run), 0 at padded 96 and 256, 1 at padded 32; ttnn.linear before: 1 per new length.
- Weight cache audio_encoder_split-weight_wp3: 175 files, 646271249 bytes, digest 5f56e40cac61... before and after.
- Not covered: F=8, the other 10 edge lengths, other boxes, a generated clip, any quality or kernel-cause claim.
- Sent: reply to ltx-rt-mac's note 81cd187f30873517 filed as 472603e9c4c0d885 (text: note-ltx-rt-mac.txt);
  `ROWS encoder proj candidate:` note posted; box hours recorded (81 s).
- Nothing is pushed. The landing waits for ltx-rt-mac's acceptance; the coordinator queues it.

## De-slop finding answered (12:35 PST 12-14)

`ttp slop`: "models: magic +5". The five numbers stay: they are the block sizes of the one explicit
MinimalMatmulConfig (M 8, K 8, N 2, subblock 2x2) at pre_block.proj, which is the design and what job 317 proved.
`get_matmul_config` decides per row count and by table entries, so it is not reused there. The 3728-line function
the scan names is not in the two files of this change (longest: 73 and 139 lines).
