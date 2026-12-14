# Draft of the chat answer (task 1906, message id 5987); rows marked TODO come from jobs er3, vo3, fl3 (er2 was withdrawn, NOTES.md section 9)

Fixed parts (checked):
- Tree's own H3 row (4x8): FABRIC_1D_RING, 8192 B payload, l1_small 65536, no trace region (common.py:125-127,147);
  with the audio traces 640 MiB (`4x8_audio_trace`, test_pipeline_minimax_h3.py:496-498). Serving today: ring, 4352 B
  (fabric default), l1_small 32768, 640 MiB (worker.py:833-884,929-952).
- L1 cost of 8192 B: routers 0 B (fixed 362,688 B: 82 slots -> 44); ring-attention mux core +614,400 B program-local
  (704,608 -> 1,319,008 of 1,460,288 B, ~141 KB left), only while attention runs; all-gather sender buffers double.
  l1_small 65536: +32,768 B a tensix core.
- Seconds, Flash Fast first + last (job fl2 = broker job 283, tree row without trace region against serving):
  10.82 / 10.85 / 10.85 against 10.86 / 10.84 / 10.88 s; +0.04 / -0.01 / +0.04 s; 4 of 4 pairs byte-equal (frames and
  sound); not clean (load 6.2-10.3; clean only tree warm + fl_1); aiclk 1350; trace use 3.1 of 80 MiB a bank.
- reconcile (Flash, fl_1): tree 10.82 = 0.78 before forward 1 + 4 x 2.14 (8.56) + 0.06 sound + 1.39 VAE + 0.04 residue
  (sum 10.83); serving 10.86 = 0.77 + 4 x 2.15 (8.59) + 0.06 + 1.40 + 0.04.
- ab-check (Flash): task 1901's jobs 253 / 257 (one set a job): 10.77-10.85 (tree) and 10.82-10.97 s (serving), forwards
  2.13-2.16, VAE 1.38-1.40, before forward 1 0.72-0.78: the same here. ErosMax stream beside task 1893's job 230: fresh
  8.85 s (0.71 + 6.46 forwards [4 small 2.71 + 2 full 3.76] + 0.43 between + 0.06 + 1.19 VAE), warm 8.35 s.
- gap (Flash first + last, 77824 rows, 4 forwards): 10.82-10.88 s against 8.0 s = 2.8-2.9 s on both sets; the device set
  moves it by 0.0 s. Open cuts (FLASH-LEFT.md 8.7, none measured here): E1 0.20-0.27 (estimate), E3+E5+E7 0.05-0.1,
  E4 0.03-0.10, E11 0.007, E8 0-0.03, E6 0.005: 0.3-0.5 s together; gap left 2.3-2.6 s.
  Streams: best passing row 9.79 s, 1.8 s over (TABLE.md:88,96); TODO this job's ErosMax rows.
- Hang fix (task 1891): reads the mesh's real payload, splits a wider halo row: no reason against 8192 B; at 8192 B one
  halo row of the split voice encoder fits one packet.
- Stale: ref2va gate l1_small 16384 comment (test_pipeline_ref2va_minimax_h3.py:54-55).
- Agreed target: ring, 8192 B, l1_small 65536, 640 MiB. FastH3's kit and proofs move the day serving's worker does; until
  then proofs of a tree for serving run on serving's set (`T1901_MESH=serving`), voice path included.
- Trace use on record: Flash on serving's set only (jobs 257 and 283): 3.1 of 80 MiB a bank, one trace live.
- Sent: FIRST and ROWS notes; reply 1 to the serving project f9ad4227af5a9513 (t1906/reply1.txt); reply 2
  bf4c2498864611cc (reply2.txt: table, kit options, trace use); rows to ltx-rt-mac 71b38cf22ff43ec6 (reply-mac.txt).
TODO: er3 rows (ErosMax stream), vo3 rows (voice, both sets), fl3 rows (Flash proposed against serving), trace use of
the stream recipe and the voice path, final TIME note, reply 3 to 1ade5085a29d15d0 and the same rows to ltx-rt-mac
(--reply e507442db34a726d), the `conclusion:` line.
