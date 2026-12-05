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
