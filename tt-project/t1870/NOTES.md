# Task 1870 notes (Flash first + last + pinned voice, hedgehog case, packet for ltx-rt-mac)

Run 7286 started 01:11 PST 12-14. Hand-off of this run by about 02:40 PST.

## Done
- 01:20 PST: reply to ltx-rt-mac note 95813a398c618a3c sent (note d8e8345e4a4e547c); DUE line in progress.md
  (native packet 04:30 PST 12-14; constructed reference forwards 1 and 2 later, see CPU-REF-PLAN.md).
- Update o926 acked: my part is (3), the CPU render starts on yyz2-d26u08, none on yyz2-d30u08.
- Fixture (records only, no answer from sulphur needed):
  - prompt: cases.json key ex4 field video_prompt (/home/smarton/fasth3/data/t1122/cases.json), 1215 chars,
    sha256 f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085. It is what serving sends for its
    hedgehog first+last Flash case after its cut #10779 (sulphur handoff11279/p2-repros.txt). Two spoken lines.
  - pictures: /home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png (sha ddf36130...) and anchor-last.png
    (sha 049fa3e5...), 1344x768; first is bit-equal to the centre-crop resize of serving's
    mode_matrix_inputs/ex4/first.jpg (PSNR 99). On yyz2-d30u08: /mnt/raid/smarton/fasth3-t1793/in/pics/.
    The lane's ex4-first.png (fa775f75) is another resize of the same picture (37.6 dB), not used here.
  - voice: /home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav sha e5c8efda351b... (FastH3's pinned
    voice; serving has no hedgehog voice file: "NO Flash voice/picture job has run on our side").
  - keys: voice arm = task ref2va, ref2va_bf16, MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; twin = task t2va with
    image + last_image, fl2va_bf16; 6 and 4 forwards; MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1.
- Box yyz2-d30u08 at 01:25 PST: occupancy free; no HOLD; build-a29b7b89691c is what trees of build key 7521c0d87053
  run on there (tasks 1841, 1842); tip bd5ff4ccf50e has that key; tree-dc803793a692 staged (tip minus 1 commit).
- CPU reference kit written by a subagent (not run): CPU-REF-PLAN.md, ref1870.py, noise1870.py, cmp1870.py,
  prep1870.sh, text1870.sh, stage1870.sh, cpujob1870.sh, guard1870.sh, upd26-1870.sh. Syntax-checked only.
  Cost: about 2.3-2.7 h a forward on 24 cores, 72 GB; task 1841's render holds CPUs 8-31 of yyz2-d26u08 until
  about 19:00-20:30 PST 12-14.

## Next
1. Device kit: drive1870.py (drive1841.py hooks over drive1842.py as base), devjob1870.sh, send1870.sh; stage tip
   tree on the box with --link-dest; ledger entry; device-lint; send through the broker (4 arms: v6 t6 v4 t4).
2. FIRST note, copy dumps and clips to /home/smarton/fasth3/data/flash-fl-voice-packet/, reads, ROWS note.
3. CPU reference: commands in CPU-REF-PLAN.md.

## 01:50 PST 12-14 (run 7286, after compaction 5)
- Updates taken at 01:46 PST: prompt-form arm (base guide's tagged prompt form for a voice job, task 1841's note of 01:25 PST) is a fifth arm
  after v6 t6 v4 t4 if the form differs, seed 42 at 6 forwards; else a line `NOT RUN prompt-form arm:` with the cost of one more job.
  Order o927 (block 0 read) is task 1843's.
- Tip bd5ff4ccf50e against dc803793a692: no file under ttnn tt_metal runtime differs, so the tip stages with --link-dest on tree-dc803793a692
  and runs on build-a29b7b89691c. Sender pattern: tt-project/t1841/send1841.sh (ttp copy rsync, occupancy, run-bg -t 600 --preemptable).
- Not yet done at 01:50: device kit (drive1870.py, devjob1870.sh, send1870.sh), tree and cell on the box, sulphur note, CPU reference start.
