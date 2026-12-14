# Task 1906: one device parameter set for the serving worker and FastH3's proofs

Answer to message id 5987 (09:51 PST 12-14). Code read at origin/ltx-rt c1386094baad. Run 7455.

## 1. Who opens the mesh with what (4x8 Blackhole Galaxy unless said)

| caller | fabric | payload | l1_small | trace region | exact devices | where |
|---|---|---|---|---|---|---|
| tree's H3 row `MESH_4X8_RING` (pipeline, transformer, perf gates; every FastH3 bench driver uses `GALAXY_MESHES[:1]`) | FABRIC_1D_RING | 8192 B | 65536 | none (0: traces go into normal DRAM, top-down) | yes | models/tt_dit/tests/models/minimax_h3/common.py:125-127,147; models/tt_dit/utils/test.py:10-13,31-33 |
| tree's `4x8_audio_trace` row | ring | 8192 B | 65536 | 640 MiB | yes | test_pipeline_minimax_h3.py:496-498 |
| tree's 4x32 traced row | ring | 8192 B | 65536 | 1,175,000,000 B | yes | common.py:128,150 |
| tree's Wormhole 4x8 row | ring | 4096 B | 32768 | none | yes | common.py:138-139,152 |
| tree's ref2va gate and perf rows | ring | 8192 B | 16384 | as the row | yes | test_pipeline_ref2va_minimax_h3.py:54-61; test_performance_minimax_h3.py:155-157 |
| tree's references, VAE perf, mock-OOM tests | ring | 4352 B (fabric default) | 16384 | none | yes | test_references_minimax_h3.py:652-658; test_performance_vae_minimax_h3.py:340-347; test_mock_oom_minimax_h3.py:76-78 |
| tree's text encoder, vision conditioner tests | FABRIC_1D | 4352 B | 32768 | none | no | test_text_encoder_minimax_h3.py:54; test_vision_conditioner_minimax_h3.py:192-198 |
| bench kit templates/broker-box | sets nothing: the driver's row | | | | | 32 drivers t18xx-t19xx use `GALAXY_MESHES[:1]`; only t1901/drive1901.py:517-530 (`T1901_MESH=serving`) and t1897/fix1897.py set others |
| serving worker `open_mesh` | FABRIC_1D_RING | 4352 B (no router config, fabric default) | 32768 | 640 MiB x resident slots x shapes (H3 Galaxy: 640 MiB) | no | /home/smarton/sulphur/ltx-server/ltx_server/worker.py:833-884,929-952 (l1_small line 943) |

- The `mesh_device` fixture (conftest.py:556-664) passes the row's values through `get_updated_device_params`
  (adds the dispatch core config, tt_py_test_utils_common/device_params.py:8-35), `set_fabric`, then
  `ttnn.open_mesh_device`. No trace region in the row and no HF_MODEL: none is set (0).
- Fabric default payload: 4 Bfp8 tiles = 4352 B; Blackhole maximum 14 tiles = 15232 B
  (tt_metal/fabric/erisc_datamover_builder.hpp:384-407; fabric_context.cpp:133-135,171-180).
- The H3 pipeline and transformer modules open no mesh themselves.
- **The tree's own H3 default for the served box: 4x8, FABRIC_1D_RING, payload 8192 B, l1_small 65536,
  no trace region, exact device count.** It differs from serving in three values, not one: payload,
  l1_small and the trace region.

## 2. What the values cost in L1 (from code, calculated; nothing run)

- Fabric router buffers sit in the ethernet cores' own L1 and have a fixed buffering space (362,688 B by
  the builder's arithmetic, erisc_datamover_builder.cpp:438-444). A slot is 48 B header + payload:
  4400 B -> 82 slots (25/25/32); 8240 B -> 44 slots (14/14/16). **8192 B costs no router L1 bytes; it
  halves the number of packets a router can hold.** (fabric_slot_allocator.cpp:71;
  fabric_static_sized_channels_allocator.cpp:678-684,770-787)
- Worker cores: ops that build their own mux size it by the channel buffer. The H3 ring attention
  (exp ring joint SDPA, the served 4x8 path: attention_minimax_h3.py:338-346,901-902) asks for 160
  buffers on each mux core: 48 + 160 x 112 + 160 x slot = **704,608 B at 4352 B, 1,319,008 B at
  8192 B, per mux core, of 1,460,288 B usable L1** (exp_ring_joint_sdpa_program_factory.cpp:1480-1496;
  fabric_mux_config.cpp:437-470). That is program-local L1 (a circular buffer region), held only while
  the attention program runs: +614,400 B, about 141 KB left on a mux core at 8192 B.
- Other ops scale too, smaller: all_gather_async sender CBs 12,288 -> 24,576 B and ring attention
  all-gather CBs 32,768 -> 65,536 B for a 2048 B page; the halo exchange mux holds 4 buffers.
  Page sizes and buffer counts are runtime values: these are the code's formulas, not readings.
- l1_small 65536 against 32768: 32,768 B more reserved at the top of L1 on every tensix core, always
  (l1_banking_allocator.cpp:46,94-110,171-194).
- Trace region 640 MiB: 83,886,080 B reserved at the top of each of a chip's 8 DRAM banks (allocator.cpp:55-68,87-96).
  The tree's row reserves none and allocates trace buffers in normal DRAM.
- What needed 8192 B: the split voice encoder's halo exchange (one halo row is 8192 B) hung at 4352 B;
  split is off in the 4x8 preset since c1386094baad. Wan's 4x32 rows use 8192 B too.
- Open: the tree's ref2va and reference gates open with l1_small 16384 (comment: the taps=3 video VAE
  encoder clashes above it), serving runs references at 32768 and FastH3's reference cells ran at 65536.

## 3. Timing jobs (step 3)

Files (commits 4a638f122173, 2be53ad7eaa9): `drive1906.py` (task 1901's driver plus the L1 and L1_SMALL memory views
and `T1906_FIRST_NEED`), `box/r1906.sh <job> <plan> <fl|ref> <flash|lightx2v|erosmax>` (one broker job, two processes:
set `tree`, then set `serving`; prints `SETS <clip>` lines with the clip digests of the two sets side by side),
`plan-flash.json` (warm + fl_1..3, the sets and seeds of task 1901's fl_after_text clips), `plan-eros.json` (the stream
recipe 4 small + 2 full as in t1893/plan-j4.json; warm + 3 clips), `plan-voice.json` (LightX2V first + last + voice,
split off; warm + 1 clip), `chain1906.sh` (blx04 side: sends the jobs one after the other through the kit with
BROKER_BOX_QUIET=1; waits while a job of task 1891 or 1895 runs or waits on the box; stops after a job that ends
neither 0 nor 7). Staged on the box in /mnt/raid/smarton/fasth3-d30u08/t1906 (ledger entry 10547 on yyz2-d30u08).

Sent 10:32 PST 12-14 from run 7455: `ttp detach t1906-chain ... chain1906.sh fl2 er2 vo2`; log and rc in
tt-project/state/runs/7455/t1906-chain.{log,rc}. Job fl2 is broker job 283 (queued behind task 1899's job 276).
Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7455/t1906-chain.rc`.

Next step when the chain has ended: read the chain log (`RC`, `SETS` and `clean:` lines; kit output in
state/runs/7455/), fetch `yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1906/out/<job>-{tree,serving}/{results,setup}.jsonl`
and `jobs/<job>-*.log` into tt-project/t1906/out/, make the rows (seconds a clip, stage split, clean flag with both
loads, AICLK, digests equal or not, L1 / L1_SMALL / DRAM / trace views per set), then the notes of step 4
(`ROWS device set:`, `TIME device set:`, reply 7879e336769ab439 to the serving project, reply e507442db34a726d to
ltx-rt-mac) and result.json with the chat message (`gap:`, `reconcile:`, `ab-check:`, `conclusion:`).
A job that ended 7 kept its rows; a job that failed or hung: no second send, write what the broker shows.

## 4. Side step (step 6): ltx-rt-mac's two corrections of task 1901's report - done 10:40 PST

Both right, checked against the code: the memory view is per DRAM bank (`*_per_bank` fields of ttnn.get_memory_view),
and `trace_denoise` is set in the 4x32 preset (pipeline_minimax_h3.py 638-649), not a 2x2 one. Dated correction line
added to /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md section 9 and to tt-project/t1901/NOTES.md (commit
8fd1c3180b1a); answered by note a0dee9e2a0611124 (reply to bf3e00d39d453768).

## 5. How a spec opens the mesh with serving's set

Until this task's driver lands: tt-project/t1901/drive1901.py with `T1901_MESH=serving` (last argument
`serving` of t1901/box/r1901.sh): `pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20,
"l1_small_size": 32768}, id="4x8_serving")`.

## 7. Coordinator update 10:35 PST: the serving project's proposal; the three sets (written 10:41 PST, run 7455)
- The serving project's note 1ade5085a29d15d0 (reply route `ttp note --reply 1ade5085a29d15d0`): proposes one H3 set:
  FABRIC_1D_RING, 8192 B payload, l1_small 65536, trace region 640 MiB (= the tree's `4x8_audio_trace` row,
  test_pipeline_minimax_h3.py:496-498). LTX workers keep 4352/32768/640 MiB. Serving moves only after its own before/after
  on d35u02. Until then FastH3's serving-tree proofs run on serving's set (ring, 4352 B, 32768, 640 MiB), voice included.
- Sets and their names in the jobs: `tree` (8192 B, 65536, no trace region; job fl2 only), `proposed` (8192 B, 65536,
  640 MiB; `T1901_MESH=proposed`, drive1906.py), `serving` (4352 B, 32768, 640 MiB; `T1901_MESH=serving`).
  `box/r1906.sh <job> <plan> <fl|ref> <model> [proposed|tree]` runs the first set (default proposed), then serving.
  Committed d7933fa1a6ce; restaged on the box by rename at 10:39 PST (sha256 equal: drive1906.py 397b5c5c8807ebde,
  r1906.sh 3b45ec83fd984edb), before er2 was sent.
- Job fl2 (broker job 283, 10:33-10:37 PST, code 0, 196 s): Flash Fast first + last, tree then serving. Rows in
  out/fl2-tree, out/fl2-serving (`python3 -I read1906.py out/fl2-tree/results.jsonl out/fl2-serving/results.jsonl tree`):
  tree 10.82 / 10.85 / 10.85 s, serving 10.86 / 10.84 / 10.88 s; pairs +0.04 / -0.01 / +0.04 s; forwards 2.13-2.17 s,
  VAE 1.39-1.41, before forward 1 0.72-0.78; frames and sound of all 4 pairs equal; clean yes only tree warm and fl_1
  (load 6.2-10.3 on the others); aiclk 1350; trace region used 3.1 MiB of 80 MiB a bank on serving's set; DRAM free per
  bank 1894.2 (tree) against 1817.4 MiB (serving: 80 MiB less, the region). `ROWS device set:` note sent 10:40 PST.
- In flight: chain `t1906-chain` (run 7455) waits on task 1891's job 284, then sends er2 (ErosMax stream) and vo2 (voice),
  both proposed then serving. Chain `t1906-chain2` waits for the first chain's rc file, then sends fl3 (Flash, proposed
  then serving). Wait check: `harness/bin/ttp detach --check state/runs/7455/t1906-chain2.rc`.
- Update (a) checks done: `_ring_8k` from f941b98652e8 (common.py:127; comment 122-123 "4x32 additionally takes the 8 KB
  router payload, matching Wan's 4x32 rows": the 4x8 row took it with the same row); `_L1_SMALL = 65536` common.py:125;
  ref2va gate `_L1_SMALL = 16384` with the comment "the video VAE's taps=3 encoder (only ref2va reaches it) clashes with L1
  above it" (test_pipeline_ref2va_minimax_h3.py:54-55, from the first H3 commit 9c96923d1bb7, 08-13): out of date, since
  serving renders references at 32768 and FastH3's sheet (picture reference) cells ran on the tree's 65536 row
  (t1809/drive1809.py:323 `GALAXY_MESHES[:1]`). The bench kit opens with the driver's row: 65536, no trace region.
- Next step when the chains end: fetch `out/<job>-{proposed,serving}/*.jsonl` and `jobs/<job>-*.log` from
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1906/, `python3 -I read1906.py out/<job>-proposed/results.jsonl
  out/<job>-serving/results.jsonl proposed`; notes `ROWS device set:`, `TIME device set:`; reply to 1ade5085a29d15d0 and
  to ltx-rt-mac (`--reply e507442db34a726d`); step 5 wording (section 5 + `T1901_MESH=proposed`); result.json.

## 8. State at the waiting hand-off (10:45 PST 12-14, run 7455)

- Reply 1 to the serving project is sent: note f9ad4227af5a9513 (text: reply1.txt), on its proposal 1ade5085a29d15d0.
  It agrees with the one H3 set (ring, 8192 B, l1_small 65536, 640 MiB), gives the L1 cost and job fl2's Flash rows.
- The fixed parts of the chat answer are in ANSWER-draft.md (tree row, serving's values, L1 cost, fl2 rows, the
  `reconcile:`, `ab-check:` and `gap:` lines for Flash). Its TODO list names what the three jobs below fill in.
- In flight, both detached from run 7455 (logs and .rc in tt-project/state/runs/7455/):
  - `t1906-chain`: er2 (ErosMax stream, proposed then serving), then vo2 (LightX2V first + last + voice, split off).
    At 10:42 PST it still waited before er2: a job of task 1891 was on the box.
  - `t1906-chain2`: waits for t1906-chain.rc, then sends fl3 (Flash first + last, proposed then serving).
- Next step, once `ttp detach --check tt-project/state/runs/7455/t1906-chain2.rc` passes:
  1. `tail -n 30` of both chain logs: the RC and `clean:` lines of er2, vo2, fl3.
  2. for j in er2 vo2 fl3, s in proposed serving: `timeout 60 scp -o BatchMode=yes
     yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1906/out/$j-$s/*.jsonl tt-project/t1906/out/$j-$s/`
  3. in tt-project/t1906: `python3 -I read1906.py out/$j-proposed/results.jsonl out/$j-serving/results.jsonl proposed`
  4. notes `ROWS device set:` and `TIME device set:`; reply 2 by `ttp note --reply 1ade5085a29d15d0` (the before and
     after rows: serving's set of today against the proposed set, digests, clean flags with both loads, trace use);
     the same rows to ltx-rt-mac by `ttp note --reply e507442db34a726d`.
  5. step 5 wording (below), result.json `message` from ANSWER-draft.md, `ttp obligation receipt o938`.
- Step 5, for other specs to cite: serving's set is `T1901_MESH=serving` on tt-project/t1906/drive1906.py (or
  t1901/drive1901.py): `pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768},
  id="4x8_serving")`; the proposed set is `T1901_MESH=proposed` (the tree's 4x8 row plus a 640 MiB trace region, the
  same values as the tree's `4x8_audio_trace` row). `box/r1906.sh <job> <plan> <fl|ref> <flash|lightx2v|erosmax>
  [proposed|tree]` runs the first set, then serving's, in one broker job; t1901/box/r1901.sh takes `serving` as its
  last argument.

## 9. Box order of message id 6005 (run 7470, written 10:58 PST 12-14): section 8's chains are gone

- 10:47 PST the old chain sent er2 (broker job 288). 10:50 PST the coordinator's update came: no further device job
  on yyz2-d30u08 until task 1908's first answers are out (the hold is over when a `tt-project/state/runs/*/progress.md`
  has a line `<time> PST ROWS set-up dependence scope:`). I stopped both chains of run 7455 (`ttp detach --stop`) and
  cancelled job 288 before it started (`tt-device-mcp kill 288`: "Job 288 cancelled"; no rc/er2 on the box). The tags
  er2 and vo2 are not used again (the kit adopts a sent job by tag): the jobs are now er3, vo3, fl3.
- In flight: `t1906-chain4`, detached from run 7470 (log and .rc in tt-project/state/runs/7470/): chain1906.sh er3
  vo3 fl3. Before each send it waits while the hold is on (code 3) and while a job of task 1891, 1895 or 1908 runs or
  waits on the box (code 0); it gives up after 240 min of waiting (exit 75, nothing sent). Each job runs the proposed
  set, then serving's set of today, one process a set. It reports each ended job with `ttp progress report`.
- Sent without a device (10:55 PST): reply 2 to the serving project, note bf4c2498864611cc on 1ade5085a29d15d0
  (reply2.txt: the table, how the kit selects each set, trace use on record, the three jobs late behind the box
  order); the rows to ltx-rt-mac, note 71b38cf22ff43ec6 on e507442db34a726d (reply-mac.txt).
- Trace use on record (update (a)): only two job logs carry an H3 trace total, both Flash on serving's set (job 257 of
  task 1901 and job 283): 3.1 MiB of 80 MiB a bank, one trace live. No log has the ErosMax stream recipe's or the voice
  path's trace use; er3 and vo3 give them (`watch/device_mem_*/trace` in results.jsonl). No job is run only for that.
- Next step, once `ttp detach --check tt-project/state/runs/7470/t1906-chain4.rc` passes:
  1. `tail -n 30 tt-project/state/runs/7470/t1906-chain4.log` (the code of each job; 75 = it gave up waiting).
  2. `bash tt-project/t1906/fetch1906.sh er3 vo3 fl3`: copies the rows and per-set logs, writes out/READ-<job>.txt.
  3. Fill ANSWER-draft.md's TODO rows; notes `ROWS device set:` and `TIME device set:`; reply 3 to the serving project
     (`ttp note --reply 1ade5085a29d15d0`: the before and after rows, digests, clean flags with both loads, trace use)
     and the same rows to ltx-rt-mac (`ttp note --reply e507442db34a726d`).
  4. result.json `message` from ANSWER-draft.md with the `gap:`, `reconcile:`, `ab-check:` and `conclusion:` lines;
     `ttp obligation receipt o938`; close ledger entry 10547 on yyz2-d30u08 if the staged folder is no longer needed.

## 10. The 12:13 PST update (run 7496, written 12:24 PST 12-14): no duplicate jobs; the report uses the serving project's rows

- 12:13 PST update (turn 7494.3): the serving project measures the three cells at both sets on yyz2-d35u02 itself (its
  note 29b59f3e15810926, its task 11110). So: `t1906-chain4` stopped with `ttp detach --stop` before it sent anything
  (rc 137); er3, vo3 and fl3 were never sent and are dropped; yyz2-c21u08 was not staged. vo3 is dropped too: it was
  the same cell as the serving project's (LightX2V first + last + voice, split unset, FastH3's voiceA reference, both
  sets), only in our bench driver instead of its worker.
- The serving project's rows (read only from its records: `ttp task sulphur show 11110`, its run 34330; label them as
  its rows): yyz2-d35u02, through its worker from a private checkout, tree tt-metal-ltx-rt-b@33060df8d39f, arm A =
  ltx-server 0eac85d40 (serving's set), arm B = 18a3c9b97 (8192 B, 65536, 640 MiB); ex4 first + last, seeds 43
  (warm-up), 44, 45; cache private-test. ErosMax stream recipe 12.61 s (broker job 104) -> 12.56 s (broker job 110);
  Flash first + last, 79872 rows, 14.92 s (broker job 116) -> 14.86 s (broker job 123); worker seconds a clip; no hang;
  clips byte-identical per seed; H3 traces about 45 MB a device of 640 MiB. No stage split, load or chip clock in its
  record. Its spec names the stream recipe 3 small + 1 full (ours: 4 small + 2 full): not settled, asked.
- Its voice cell (driver t11110v, run 34399): leg voice-A sent 12:09 PST, not ended at 12:24 PST. Its worker moves to
  the agreed set only after the voice rows pass; it sends them to FastH3 by note.
- Sent 12:19-12:21 PST: reply 3 to the serving project, note 181ed48e3cee25e5 on 29b59f3e15810926 (reply3.txt: asks for
  its rows table, recipe, stage split, load, chip clock, voice rows, the commit and the day; states the dropped jobs and
  that our kit and proofs move the day its worker does); outcome to ltx-rt-mac, note 55544bdb6e07ac79 (reply-mac2.txt).
  Notes `ROWS device set:` and `TIME device set:` posted; obligation o938 progress recorded.
- Ledger entry 10547 (staged folder on yyz2-d30u08): rows and logs were already here (out/, jobs/; the clip digests are
  in results.jsonl, 4 of 4 equal), no job of this task in the broker; folder removed and the entry closed 12:23 PST.
- The final chat answer is ANSWER-draft.md (the `message` of run 7496's result.json).
- Left for a later task (follow-ups in the hand-off): move FastH3's proofs for serving from `T1901_MESH=serving` to
  the agreed set the day the serving worker moves; the out-of-date l1_small 16384 comment and value of the tree's
  ref2va gate (test_pipeline_ref2va_minimax_h3.py:51-52).
