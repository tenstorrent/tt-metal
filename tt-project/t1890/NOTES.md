# Task 1890: Flash sparse route, capture + policy isolation + sink control (design by ltx-rt-mac)

Run 7369 started 04:59 PST 12-14. no_push: nothing of this goes on ltx-rt. Hand-off only to the run folder's result.json.

## Done
- check-1880-figure (05:05 PST): ltx-rt-mac's reading stands. 94.7673 % is the measured final-mask agreement on the
  106 sampled blocks of the 1880 fixture; 98.85 % is an estimate over the 512 x 512 grid assuming equal hits. The 286 of
  483,224 threshold-only differences come from bf16 against fp32 key centroids; the device pool outputs (q_bar,
  kc_local) are allocated bf16 (sol_prepass.py:528-534 at bd5ff4ccf50e), so a CPU fp32-against-bf16 read proves no
  device dtype repair. Note to ltx-rt-mac: 8ab920916ca372c3 (text in /home/smarton/fasth3/data/t1890/notes/first.txt).

## Design of the capture (part A)
- Driver `drive1890.py` = wrapper over the staged `drive1842.py` (the voice packet's base driver), seeds [42] after one
  warm clip of seed 41, Flash 6 forwards, 1344x768 243 frames, mesh (4,8), TP 4 x SP 8, bf16.
- Keys: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2
  MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_LOWRES_STEPS=0 (schedule S; the edge-last patch is task 1882's).
- Arms: t6 = first + last (fl2va_bf16, 47 kept blocks, edge kept 45), v6 = first + last + voice (ref2va_bf16, 49 kept,
  edge kept 47). Captured: forward 3, kept block 2 (interior) and the edge block.
- Per call: Q and K after the fused norm + rotary op (one op: after-norm and after-rotary cannot be read apart), real
  rows, 56 heads, bf16 as float16 files per shard; the interior block's mask words (one uint32 0/1 word per head, Q
  block, K block: not bit-packed) read before `_sol_attention` frees them; one log line per attention call.
- Geometry: v6 rung 79872 = 9984 rows/device, 156 blocks/shard, nb_pad 160, logical 78205 (last shard 129 full blocks
  + 61 rows); t6 rung 77824 = 9728 rows/device, 152 blocks/shard, nb_pad 160, logical 77690 (149 full + 58 rows).
- Box: yyz2-d30u08 through its broker only (`send.sh` of the broker-box kit, budget 570, -t 600 --preemptable).
  Rig to copy from (read only): /mnt/raid/smarton/fasth3-d30u08/t1870 (bin/drive1842.py, in/hedgehog, job.env).
  My folder on the box: /mnt/raid/smarton/fasth3-d30u08/t1890.

## Next step
1. Write drive1890.py and arm1890.sh here, stage them on the box (ledger entry), run `arm1890.sh <arm> collect`.
2. Send t6 then v6 through the broker; FIRST note; then parts B and C on CPU (yyz2-d26u08 or blx04 via fasth3-cpu).
