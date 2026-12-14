**Device set (message id 5987): one set for H3, and it costs no seconds**

**1. The tree's own H3 defaults, and what 8192 B costs**

- The tree's H3 row for the 4x8 mesh: FABRIC_1D_RING, 8192 B fabric payload, l1_small 65536, no trace region; with the audio traces it adds a 640 MiB trace region (the tree's `4x8_audio_trace` row). Serving today: ring, 4352 B (the fabric default), l1_small 32768, 640 MiB.
- L1: 8192 B costs nothing in the fabric routers. Their buffer is a fixed 362,688 B; it holds 44 packets instead of 82. It costs 614,400 B of L1 on the ring-attention mux core, only while attention runs (704,608 -> 1,319,008 of 1,460,288 B, about 141 KB left), and the all-gather sender buffers double. l1_small 65536 takes 32,768 B more on each core.
- Seconds: none, on two boxes (table below).

**2. The one set**

Agreed with the serving project for H3 workers: FABRIC_1D_RING, 8192 B, l1_small 65536, trace region 640 MiB. LTX workers keep 4352 B / 32768 / 640 MiB. Nothing needs the difference. The hang fix of task #1891 is no reason against 8192 B: it reads the mesh's real payload, and at 8192 B one halo row of the split voice encoder fits one packet.

**3. Seconds before and after**

| Cell | Box | Whose rows | Serving's set today | New set |
| --- | --- | --- | --- | --- |
| ErosMax stream recipe | yyz2-d35u02 | the serving project's (its task 11110), broker jobs 104 and 110 | 12.61 s | 12.56 s |
| Flash first + last, 79872 rows | yyz2-d35u02 | the serving project's, broker jobs 116 and 123 | 14.92 s | 14.86 s |
| Flash Fast first + last, 77824 rows | yyz2-d30u08 | FastH3's, broker job 283 | 10.86 / 10.84 / 10.88 s | 10.82 / 10.85 / 10.85 s |

- The serving project's rows are seconds a clip through its worker, on a private test cache; its record has no stage split, host load or chip clock. FastH3's row is device seconds, at host load 6.2-10.3, so not a clean run, and its new-set arm is the tree's row without the trace region.
- No hang in any job. Clips are byte-identical per seed between the two sets in all three cells (FastH3's: frames and sound, 4 of 4).
- FastH3 did not repeat the serving project's cells (the 12:13 PST update): its three planned jobs (ErosMax stream, voice, Flash with the trace region) were never sent.

**Open**

- The voice rows (LightX2V first + last + voice, both sets) are the serving project's. Its job was queued on yyz2-d35u02 at 12:09 PST and had not ended at 12:21 PST. Its worker moves to the new set only after they pass. I asked it for its full table, the commit and the day (note 181ed48e3cee25e5).
- FastH3's kit and proofs move the day the serving worker does. Until then every FastH3 proof of a tree for serving runs on serving's set of today (`T1901_MESH=serving`), the voice path included. FastH3's other drivers already open with 8192 B and l1_small 65536; the move adds the 640 MiB trace region.
- Not settled: the serving project's record names its stream recipe as 3 small + 1 full; FastH3's stream rows are 4 small + 2 full. Asked in the same note.
- The tree's reference gate still opens with l1_small 16384 and a comment that more clashes with the video VAE encoder. Serving renders references at 32768 and FastH3's reference cells ran at 65536, so the comment is out of date.

gap: Flash first + last (77824 rows, 4 forwards, device seconds, broker job 283): 10.82-10.85 s on the tree's row and 10.84-10.88 s on serving's set against 8.0 s: 2.8-2.9 s over on both; the set moves it by 0.0 s. Open cuts (FLASH-LEFT.md 8.7; estimates, none measured here): E1 0.20-0.27 s, E3+E5+E7 0.05-0.1 s, E4 0.03-0.10 s, E11 0.007 s, E8 0-0.03 s, E6 0.005 s: 0.3-0.5 s together; gap left 2.3-2.6 s. ErosMax stream: no device-seconds row of this task; on record task #1893's job 230 with 8.85 s fresh and 8.35 s warm, 0.85 and 0.35 s over; the serving project's rows are worker seconds and move by -0.05 s with the set.

reconcile: broker job 283, clip fl_1. Tree's row: 10.82 s = 0.78 before forward 1 + 4 x 2.14 (8.56) + 0.06 sound + 1.39 VAE + 0.04 unassigned (sum 10.83). Serving's set: 10.86 s = 0.77 + 4 x 2.15 (8.59) + 0.06 + 1.40 + 0.04 unassigned. The serving project's rows carry no per-step or stage split, so they are not reconciled here; asked for in note 181ed48e3cee25e5.

ab-check: Flash first + last beside task #1901's jobs 253 (tree's row) and 257 (serving's set): 10.77-10.85 and 10.82-10.97 s, forwards 2.13-2.16 s, VAE 1.38-1.40 s, before forward 1 0.72-0.78 s: job 283 reads the same on every stage. Beside task #1893's fresh-input table: Flash first + last 10.82 s fresh, the same; ErosMax stream 8.85 s fresh = 0.71 + 6.46 forwards + 0.43 between passes + 0.06 sound + 1.19 VAE. The serving project's rows are about 3.7 s (stream) and 4.0-4.1 s (Flash) above these device-seconds rows. They are worker seconds on another box, and its record has no split, so how much is host work around the device and how much the recipe or the row count is not known: not reconciled, asked for.

conclusion: one set for H3: ring, 8192 B, l1_small 65536, 640 MiB. 8192 B costs 0.6 MB of L1 on the attention mux core and no seconds: 0.0 s on Flash in FastH3's job, -0.05 and -0.06 s a clip in the serving project's two cells. The serving worker changes after its voice rows pass, and FastH3's kit and proofs change the same day.
