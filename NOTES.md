# t1104 notes (learned latent upscaler on the device)

State at 10:57 PST 12-01:
- Spike passed (blx04 job 942): block 10.17 ms at 48x84, 4.79 ms at 32x56; conv over frames 8.31 / 4.57 ms.
- Port committed: 36ab4cd6f2c5 (code; on a00b15d533d4, the module). 396 added lines against origin/ltx-rt
  (limit 400). Host tests: 76 passed. The net is built at pipeline load when MINIMAX_H3_LOWRES_UPSCALER names the
  weights file (a trace's replay may overwrite buffers allocated after its capture); a request picks it with
  MINIMAX_H3_LOWRES_UPSCALE=learned. Odd heights (26x46, 30x40) raise ValueError: follow-up.
- RULE.txt written 10:48 PST in /home/smarton/fasth3/private/fine-noise/two-pass-upscaler (ledger #6847).
- Job 2 (label port): chain `chain1104-port` (ttp detach, run 3996), blx04 job 951 submitted 10:49 PST.
  Driver tt-project/t1104/drive_t1104.py; output /home/smarton/fasth3/data/t1104/port (results.jsonl: probe rows
  and clip rows; setup.jsonl; renders.jsonl). Done file: tt-project/t1104/chain1104-port.done.

Next steps:
1. Read port/results.jsonl: resize alone (pcc), whole net parity (host_unchunked / host_chunked_1094 pcc, max_abs),
   first_call_s (compile), call_s (steady), stage split, the 2pl clips' upscale_s and render_s, bytes_as_task_1102 of
   d4-fl-c4-s42 and 2p-fl-ca-s6 (must be true), 'whole net, after the requests' vs_before_any_request_max_abs (0).
   If `resize` says 'host fallback': move the fallback into the module before landing (stay under 400 lines).
2. `ttp detach cpu1104 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1104/cpu1104.sh` (export + m1104.py:
   shimmer, verdict in /home/smarton/fasth3/data/t1104/measures/shimmer-table.txt, ghost stills, pairs, bgstab).
3. TABLE.txt + index.html in the result folder; look at ghost-ca-s6.f160.jpg; `ttp notify` time + parity, shimmer.
4. Landing: `ttp checks --target origin/ltx-rt`; -land branch = origin/ltx-rt + cherry-picks of a00b15d533d4 and
   36ab4cd6f2c5; tree copy of that head + `chain1104.sh <head> default` (job 3; crc a851c9e3 / 98059552);
   `ttp push --detach`; `ttp note "landed: ..."`; one note to sulphur (Update 10:09 PST); notify.
