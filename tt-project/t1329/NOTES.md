# t1329 notes (host-side cuts of the 10 s stream clip)

State at 06:55 PST 12-05:
- Code: branch ttp/t1329-host-side-cuts-of-the-10-s-stream-clip-d, head c03c0c2ef67d on ab1329921b92 on a7d5d4bbed62 (ltx-rt tip).
  - ab1329921b92: all keyframes of a request in one encoder call (two passes: 1 call instead of 4).
  - c03c0c2ef67d: the refine pass's noise is drawn on a host thread while the first pass runs.
- Review lane (ponytail) passed on c03c0c2ef67d: state/runs/4827/ponytail.json (one optional note).
- Drivers: tt-project/t1329/ (commit e591aea963e4 on fasth3-opt), table script table1329.py.
- The one timing job: blx04 broker job 755, submitted 06:41 PST by chain `chain1329` (ttp detach; state a.state, rc a.done).
  Broker log /var/log/tt-device-broker/2026-12-05_144102_755.log. Output /home/smarton/fasth3/data/t1329/out/srv/
  (renders.jsonl, setup.jsonl, run.log, done or stopped).
- Plan (plans/srv.plan): per split (one pass 4; two passes 3 small + 1 full) warm-ups, then blocks old1 new1 old2 new2 of
  seeds 44 and 42; then .prof (decode profile with device sync), .snd (sound trace kept), .reuse (prompt reuse on).

What the result means:
- old minus new per split = seconds the two commits save (old = per-keyframe encoder calls + refine noise on the request thread).
- same_as_first / latent sha / crc32 / audio sha equal across variants = output unchanged (task 1316 refs in table1329.py).
- .prof: decode device_synced against readback_join says whether the 0.43 s is device wait (expected) or host copying.
- .snd: _decode_audio with the trace kept (expected about 0.06 s against 0.32-0.37 s eager).
- .reuse: _encode_request_prompt when the same prompt and pictures come again (expected 0.44 -> 0.02 s).

Next step, exactly:
1. `python3 tt-project/t1329/table1329.py /home/smarton/fasth3/data/t1329/out/srv/renders.jsonl`
2. Judge: if both cuts gain and outputs are identical and origin/ltx-rt is still a7d5d4bbed62: `ttp checks`, then
   `ttp push --detach` of c03c0c2ef67d (the job's .new clips are the default-path run on that exact head).
   If ltx-rt moved or one cut shows no gain: a -land branch with the gaining commit(s) rebased, prep1329.sh <sha>,
   one more default-path job on that head, ponytail on that head, then push.
3. After the landing: `ttp note "landed: <sha> ..."`, one `ttp note --to sulphur` per commit, bin/fasth3-gap-row,
   tp-commit of a.state/a.results/a.ran, `ttp obligation receipt o497`, result.json with the tables.

## Added 06:57 PST: reads so far (for the hand-off table), and what else runs

- Driver now 3c87b719e4bb: each clip record also has `waits` ([trace|sync, start, s, thread]): the request thread's time
  inside `ttnn.execute_trace` and `ttnn.synchronize_device`. table1329.py prints, per forward of the denoise window:
  time in trace calls, in syncs, and host time outside both (the beyond-list's host-against-device split of a forward).
- `ttp checks --detach` started 06:54 PST on c03c0c2ef67d: result `ttp checks --result tt-project/state/runs/4827`.
- `ttp slop --diff a7d5d4bbed62..HEAD`: "models: magic +2" only.
- o496 (message id 3142, blur at 4 steps): nothing in this task's plan changed for it; the hand-off gives the seconds
  these cuts free in the stream budget for an extra refine forward.

Bucket reads (records: task 1249 job 474 rows-v1ts.txt, task 1316 job 720):
- sound decode 0.32-0.37 s: the timing drivers of tasks 1249 and 1316 ran the sound decoder eagerly; with the trace kept
  (serving keeps it) a replay is about 0.06 s. So the 10.01 s over-counts by about 0.32 s; no cut needed in the tree. `.snd` confirms.
- decode read-back and join 0.43 s: the wait for the device to end the decode (finish pool), not host copying. No host
  cut; task 913 found no same-output cut inside the decode. `.prof` (device_synced) confirms.
- picture encode 0.166 s one pass, 0.36-0.40 s two passes: one encoder call per keyframe (4 calls with two passes). Cut: ab1329921b92.
- set-up before the first forward 0.07 s: the `_denoise` preamble (schedulers, uploads). No cut found.
- second-pass set-up 0.61 s: learned upscale 0.30-0.35 s (eager device net; proposal: trace it), hand-off rows + refine
  noise + scale_noise 0.09-0.12 s (cut: c03c0c2ef67d draws the noise beside the first pass), refine preamble 0.1 s,
  first full-size step 0.1-0.2 s over a steady forward, second picture encode 0.19 s (inside ab1329921b92).
- beyond the list: the four forwards 7.52-7.58 s (host share: `waits`), text encode 0.44 s (kept by default per prompt +
  picture hash, so a stream's clips with new pictures get no reuse; `.reuse` gives the repeat case, 0.018 s in task 1249),
  upscaler trace (est. 0.2 s on two passes), the old drivers' noise hash on the timed path (est. 0.06-0.08 s over-count).
