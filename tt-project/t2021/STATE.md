# Task 2021 state (run 8221), 18:45 PST 12-16

Done: marks branch `t2021-marks` (local, never pushed; NOTES.md there, head 99cbdf23ab30); driver, box script, reader here.
First retime job (broker 365) ran the wrong recipe (request steps 8 = one pass of 7 full forwards): rows dropped.
Sent: `retime2-1` = broker job 369 on yyz2-c21u08 (web default first + last 10 s, sides p1/p2 of the marks, tree-db9c8dcfac1f).
  rc file: tt-project/state/runs/8221/t2021-retime2.rc ; record: tt-project/t2021/broker/retime2-1.rec
  read: rsync the lane's t2021/out/retime2/ to /home/smarton/fasth3/data/t2021/out/retime2/, then
  `python3 tt-project/t2021/read2021.py /home/smarton/fasth3/data/t2021/out/retime2 parts`

Build design (push branch `ttp/t2021-h3-two-pass-step-loop-overlap-host-and-d`, no code yet at 18:45):
- policy.py: STEP_OVERLAP_ENV = "MINIMAX_H3_STEP_OVERLAP", `on` (default) / `off`; step_overlap(env) like refine_sound.
- _denoise: with the key on, convert the padded latent rows to host ttnn tensors (from_torch on_host=True) between
  prepare_static_sources and the static block's synchronize_device; ttnn.to_device + StateTensor.update at today's place.
- refine: the noise thread also computes (1 - t) * noise; _denoise_refine adds t * rows. CPU test: torch.equal of both.
- LCM device ops (0.07 s) are device time on a serial device: not cut by an overlap.
- driver SIDES must use on/off values for the key (today "1"/"0").
Orders: 6956 (picker cell is task 2032's; no HyperFlow pins arm here); 6976 (until 19:45 PST read the broker status
before each submit, wait while a t2035 job is queued).
Next: read retime2, stop bar 0.1 s; else code, stage tree (detached), job `web`.
