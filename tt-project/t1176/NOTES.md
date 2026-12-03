# Task #1176 notes: ErosMax low-step file, text scene forward 1, block by block (device against ComfyUI)

Times are PST (logs are UTC; PST = UTC - 8 h). Say ErosMax, never Turbo, for `/home/sulphur/models/v1/v1t.safetensors`.

## State at 16:58 PST 12-02 (run 4308): DONE. Nothing of this task is running; no further device job.

What ran
- ComfyUI (commit 89f6f3d5e3c6, fp32, CPU, the file's own RoPE frequencies), forward 1 of text scene c4 on its saved
  input, a hook after each block: 15:34 to 16:06 PST 12-02 (`blocks1176.py` through `run1176cpu.sh`). Its output is
  bit-equal to the saved x0-0 (video and audio); its text conditioning is bit-equal to the saved cond.npy.
- blx04 broker job 289: submitted 15:47, ran 16:29:37 to 16:31 PST 12-02, 108.3 s, exit 0, `--preemptable`, 600 s
  limit; tree 3159993419c8, label v1t.rb, arm x, 448x256, the four off, full attention, LCM, untraced, forward 1
  twice in one process with the rows read back (bfloat16) at the entry of block 1 and after each block.
  Log `/var/log/tt-device-broker/2026-12-02_234717_289.log`. Its forward-1 output against ComfyUI equals job 250's
  (video 0.99403, audio 0.95771; `/home/smarton/fasth3/data/t1176/tmp/fwd-check.txt`). Job count: 1 of 2.
- `cmp1176.py` wrote `blocks-a.txt` (16:36 PST); `feat1176.py` (this run) wrote `blocks-a-features.txt` (16:44 PST).

Result
1. The gate. Rows entering block 1, device against ComfyUI: audio PCC 0.9999928 (rel err 0.0048), video 0.9999929
   (0.0047), text 0.9992880 (0.0377): the text rows are UNDER the 0.9999 gate. 266 of 270 text rows under 0.9999,
   20 under 0.999, 4 under 0.99 (rows 116, 152, 248, 108). The device encodes the prompt itself (weights cache
   `text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP`, then the model's text projection; `drive_t1176.py:556` hands the
   pipeline the prompt); ComfyUI ran the same Qwen3-VL file in fp32 on CPU. So the two forwards do not start equal,
   and the block table cannot be laid on a block's own arithmetic.
2. Two equal device runs: bit-equal at the entry and after each of the 50 blocks, audio, video and text.
3. The table, with that caveat. Plain PCC: audio 0.9999 or more through block 30, first under after block 31
   (0.999790), under 0.999 after 33, under 0.99 after 38, lowest 0.979883 after 44, 0.997069 after 50. Video under
   0.9999 after block 1 (0.999053), under 0.999 after 26, under 0.99 after 33, under 0.95 after 43, lowest 0.934285
   after 44. Each feature on ComfyUI's own scale: both leave at block 1 (0.999716, 0.999606), drift to block 29, slide
   from blocks 30-31 to 0.901920 (audio) and 0.937328 (video) after block 50. No single block breaks (largest
   one-block rise of rel err 0.03 to 0.04).
4. Correction: job 250 (task #1162) ran untraced (`trace_denoise` false in its setup.jsonl). "job 250 ran traced" in
   t1170's notes and in DIFF.txt's section of task #1170 is wrong; the new DIFF.txt block says so.

Written
- `/home/smarton/fasth3/private/turbo-sampler/DIFF.txt`: block CHECKED BY TASK #1176 appended 16:50 PST 12-02 (earlier
  bytes equal). Commit e5d8bbcf337e holds the tables and scripts here; o423 progress and receipt filed 16:54 PST.
- `/home/smarton/fasth3/private/turbo-sampler/CELLS.txt`: header, cell 4 (a passage appended) and the NOT RUN line.
- `/home/smarton/fasth3/private/turbo-sampler/TABLE.txt`: a short block appended.
- `/home/smarton/fasth3/private/turbo-sampler/reference/blocks-f1-c4.txt`, `blocks-f1-c4-features.txt` (copies of
  `blocks-a.txt`, `blocks-a-features.txt` here).

Disk (`/home/smarton/fasth3/data/t1176`, 2.7 G left of 9.4 G; ledger entry 7026 on blx04, ends 2026-12-09 15:33 PST)
- Removed 16:51 PST 12-02: `out/v1t.rb/v1t.rb-c4r-r-f8-x-s42.2.blocks` (bit-equal to run 1) and `comfy/b00.npy` ..
  `b49.npy` (they come back with `run1176cpu.sh`, 32 CPU-minutes).
- Kept for the proposed step: `out/v1t.rb/v1t.rb-c4r-r-f8-x-s42.1.blocks` (`in.all.pt`, `b00.pt`..`b49.pt`,
  `b49.all.pt`; 2.5 G), `comfy/in.npy`, `comfy/layout.json`, the records and logs.
- If the proposed step is not taken: `rm -rf /home/smarton/fasth3/data/t1176`, then `ttp machines change close 7026`.

## Proposed next step (NOT started; needs its own task)

CPU only, about 35 min on 4 threads through fasth3-cpu, no device job: ComfyUI's forward 1 again with the device's 270
text rows put in at the entry of block 1 (rows [0,270) of `in.all.pt` of run 1, as fp32; a forward pre-hook on block 1
in `blocks1176.py`'s style), the rows kept after each block.
- (a) Its clean estimate against ComfyUI's saved x0-0: what the text rows alone cost in fp32. Audio near 0.96: the
  gap is our text encode. Audio near 0.9999: the gap is in the device's 50 blocks.
- (b) Run 1's kept device rows against these rows with `cmp1176.py` / `feat1176.py`: the like-for-like block table
  (equal text rows on both sides), which names the first block where the device's own arithmetic leaves.
Not checked here: which part of the device's text encode differs (encoder precision or projection), the output head
on its own, forwards 2-8 inside the stack, a second seed or scene, the four on, a bit compare across two processes.
