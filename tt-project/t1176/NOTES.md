# Task #1176 notes: ErosMax low-step file, text scene forward 1, block by block (device against ComfyUI)

Times are PST (logs are UTC; PST = UTC - 8 h). Say ErosMax, never Turbo, for `/home/sulphur/models/v1/v1t.safetensors`.

## State at 15:55 PST 12-02 (run 4286)

Step 1, the CPU forward of ComfyUI with a hook after every block: RUNNING, detached (`t1176-cpu`).
- started 15:34 PST; block 18 of 50 saved at 15:53 PST (about 35-45 s a block); expected end about 16:15 PST.
- script `tt-project/t1176/blocks1176.py` through `run1176cpu.sh` (fasth3-cpu, python -I, ComfyUI at 89f6f3d5e3c6,
  fp32, the file's own frequencies, forward 1 on the saved input of `/home/smarton/fasth3/data/t1125/ref/text-c4/`).
- outputs `/home/smarton/fasth3/data/t1176/comfy/`: `in.npy` (rows entering block 1), `b00.npy`..`b49.npy`,
  `layout.json` (4210 rows x 5376: text [0,270), audio [270,626), video [626,4210)), `blocks.jsonl`, `run.log`,
  and `done.json` at the end.
- log and exit code: `tt-project/state/runs/4286/t1176-cpu.log`, `t1176-cpu.rc`.
- It counts only if `done.json` says exit 0 and `output_bit_equal_to_saved` true (the hooked forward's output is
  bit-equal to the saved x0-0). If not: the rows do not count; find the cause and rerun the CPU step.

Step 2, the device job: blx04 broker job 289, submitted 15:47 PST by the chain `t1176-a`, QUEUED, 6th in line at
15:53 PST (behind 277 running, 279, 281, 286, 287, 288). No urgent flag: end of the line, first in first out.
- chain `tt-project/t1176/chain1176.sh a` (detached from `/home/smarton/fasth3/data/t1176`, resumable); never edit
  it while it runs. Its files: `tt-project/t1176/a.state` (`a.1 job 289`), `a.log`, `a.results`, `a.ran`, `a.done`,
  `spec-a.txt`; its log and exit code `tt-project/state/runs/4286/t1176-a.log`, `t1176-a.rc`.
- the job: `run1176.sh` on the tree of job 250 (3159993419c8), 448x256, `--preemptable`, 600 s, untraced, arm x of
  label v1t.rb (the four off, full attention, LCM, forward 1 fed ComfyUI's saved input), the same clip twice
  (`c4r-r-f8-x-s42.1`, `.2`). The driver `drive_t1176.py` wraps each block's call and reads the rows back.
- broker log `/var/log/tt-device-broker/2026-12-02_234717_289.log`; the arm is proven by its `load_switches=` line.
- outputs `/home/smarton/fasth3/data/t1176/out/v1t.rb/`: per run `v1t.rb-c4r-r-f8-x-s42.<1|2>.json` (record with
  `blk`, `blk_error`, `warnings`, `arm_env`), `.fwd.pt`, and `.blocks/` (`in.all.pt`, `b00.pt`..`b49.pt`, `b49.all.pt`).
- a second job only if the first is cancelled, preempted or killed, or exits 7 (2 jobs at most; never 1200 s).

Step 3, the compare: `tt-project/t1176/cmp1176.py` (tested on made-up rows only). The chain runs it after the job
and writes `tt-project/t1176/blocks-a.txt` and `blocks-a.txt.json`. By hand:
`(cd /home/smarton/fasth3/data/t1176/cwd && /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
/home/smarton/fasth3/tt-metal/python_env/bin/python -I -B /home/smarton/fasth3/tt-metal/tt-project/t1176/cmp1176.py
/home/smarton/fasth3/data/t1176/comfy /home/smarton/fasth3/data/t1176/out/v1t.rb
/home/smarton/fasth3/tt-metal/tt-project/t1176/blocks-a.txt)`. Exit 3: no complete device run. Exit 4: ComfyUI's
rows not proven bit-equal.

## Next steps at the wake (in order)

1. CPU run: `cat tt-project/state/runs/4286/t1176-cpu.rc` (0) and `/home/smarton/fasth3/data/t1176/comfy/done.json`.
2. Chain: `tt-project/t1176/a.done`, `a.results`, `a.log`; `tt-device-mcp status -j 289`. A failed job: quote its
   last 20 log lines and its first error line before naming a cause.
3. Prove the arm: `grep -a 'load_switches=\|arm_switches=' /var/log/tt-device-broker/2026-12-02_234717_289.log`
   (accurate, hifi2 x3, H3_SOL_ATTN=0, lowres steps 0, sampler lcm, trace_denoise False).
4. Each record: `warnings` empty, `blk_error` absent, `blk` = passes 8, kept 52 files, order_is_stack true.
5. Cross-check forward 1's output against job 250 (task #1162: video 0.99403, audio 0.95771), read only:
   `fasth3-cpu python_env/bin/python -I tt-project/t1125/cmp1125.py /home/smarton/fasth3/data/t1176/out/v1t.rb <txt>`.
6. Read `blocks-a.txt`. Stop conditions of the spec:
   - rows entering block 1 under PCC 0.9999 on audio or video between the two layouts: that is the finding; end.
   - run 1 against run 2 about as far apart as the device from ComfyUI: the gap is run-to-run spread; end.
   - else: the first block where audio leaves (levels 0.9999, 0.999, 0.99, 0.95), and whether video leaves there.
7. Step 4: append a block headed with task #1176 at the end of
   `/home/smarton/fasth3/private/turbo-sampler/DIFF.txt` (after CHECKED BY TASK #1170, its NOT CHECKED list named
   this very run as the next step) and add to cell 4 of `CELLS.txt` (line 35 on, plus the header line 2-3 and the
   NOT RUN line 91-93). Keep every earlier block as it is. Copy the table to
   `/home/smarton/fasth3/private/turbo-sampler/reference/blocks-f1-c4.txt`.
8. Remove this task's saved block rows after an `ls` (literal paths): `/home/smarton/fasth3/data/t1176/comfy/in.npy`,
   `b00.npy`..`b49.npy`, and `/home/smarton/fasth3/data/t1176/out/v1t.rb/v1t.rb-c4r-r-f8-x-s42.1.blocks`, `.2.blocks`.
   Ledger entry 7026 on blx04 covers the folder (`ttp machines change close 7026` once the folder is gone).
9. `tp-commit` what changed, `tp-commit --check`, `ttp obligation receipt o423 "<evidence>"`, hand-off with
   `message`, `cells` (f1-blocks-comfy, f1-blocks-device, f1-device-repeat) and `no_push`.

## Facts checked in run 4286

- Job 250 (task #1162) ran untraced: its `setup.jsonl` has `trace_denoise` False on 4x8. The remark in t1170's
  notes and in DIFF.txt ("job 250 ran traced") is wrong; say so in the hand-off and in the new DIFF.txt block.
- Block forward in the job tree: `forward(self, spatial_1BND, logical_n, temb, ...)`, called as `hidden = block(`
  at `transformer_minimax_h3.py:823`; the driver's wrapper matches it. The pipeline is made with `warmup=False`, so
  the first pass through the 50 blocks is forward 1.
- Device rows: packed [text | audio | video], real rows first; audio = [n-3584-356, n-3584), video = [n-3584, n).
  The device's text rows come from our own text encode (cond.pt, a pickle, is never read), so text is compared only
  when the counts match.
- ComfyUI's block norms grow fast (after block 2: video 889870 against 9506 at entry): a few large features can
  carry a whole-segment PCC, so the table also has a median per-row PCC.
