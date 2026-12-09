# t1597: FastH3 device lane on f201 (TYO2, om-f2-gbh01)

Order: message ids 4379 and 4386 (order key o634). Lane folder on f201: `/home/smarton/fasth3-f201` (ledger change #8483,
ends 2026-12-23 01:14 EST; its undo is in the ledger entry). Touch only that folder there.

## Done (run 6035, 2026-12-09)
- 01:08 EST: f201 is on `machines.allowed`. Notes sent: Quad 933288ef24b29c0b, sulphur 77fbef8301b8df52 (answers: none yet).
- 01:13 EST: coordinator update acked: f201 is shared with serving (message id 4386); set up beside Quad's run and sulphur's
  set-up at nice 19; device jobs only through the box's broker under the lock shared with Quad. Run 6035's Restrictions
  block names neither 4379 nor 4386, so run 6035 does CPU-side set-up and notes only and opens no device.
- 01:14 EST: lane folder made, ledger #8483.
- Box facts: hostname OM-F2-GBH01, Ubuntu 22.04, Python 3.10.12, 64 CPUs, 566 G RAM, /home/smarton on nvme1n1 (4.8 T free),
  / is 91% full (nothing goes there), uv at /usr/local/bin/uv, no hf, no ccache. tt-device-broker runs with the device
  lock (TTDEV_LOCK=1: only broker jobs open chips; TTDEV_EXPECTED_CHIPS=32). `tt-device-mcp run-bg -w DIR -t S --preemptable`.
- Quad task #15458 holds f201 exclusive since 01:05 EST (post-visit health run): no device opened.

## Design
- T=/home/smarton/fasth3-f201, W=$T/tree-ba296b215de6 (git archive of ltx-rt ba296b215de6), B=$T/build-f1d42f712847
  (rsync of blx04's /home/smarton/fasth3/data/builds/f1d42f712847), venv by uv, Flash + base H3 from Hugging Face with
  no token, adapters and upscaler by rsync from blx04, sha256 against blx04's lists. CPU work nice 19, cores 56-63.
- job1597.sh is a broker job (preemptable, at most 600 s): returns 0 for done and for stopped-on-time, verdict in
  jobs/<tag>/result; chain1597.sh (blx04 side, chainlib) sends leaf-build jobs, then the proof job, then ROWS.txt.

## State at 01:28 EST 12-09 (run 6035)
- Written: box1597.sh (box side: venv, weights from Hugging Face, sha256, import check), stage1597.sh (blx04 side:
  `all` = small files, upscaler, venv, weights in the background, tree, build copy, import check, adapters; 10 markers
  DONE-{small,tree,build,venv,check,flash,base,transformer,adapters,upscaler} in the lane folder), drive_flash1597.py
  (t1594's driver, switch T1597_BUILD=1), job1597.sh (the broker job: verdict in jobs/<tag>/result, exit 0 unless FAILED).
- 01:22 EST: the message id 4386 exception arrived as a new binding restriction; 01:25 EST (turn 6046.1): it is in the
  charter, the proof clip may run through f201's broker under the lock shared with Quad (preemptable, at most 600 s).
  When READY: add f201's line to harness/bin/fasth3-lanes.txt and to the box list in the coordinator rule 'Device submit
  script (FastH3, #1359)', commit both by file name (follow-up 16673; harness test test_lanes_file).
- Still to write: chain1597.sh (chainlib; broker jobs under `ttp lock f201`), probe1597.sh, ready1597.sh.
- Set-up launch: `ttp detach setup1597 --idle-ok "waits on copies to f201 and its downloads" -- tt-project/t1597/stage1597.sh all`
  (log and rc in the run folder of the run that launched it; weights log /home/smarton/fasth3/data/t1597/weights.log).
- Obligation o634: `ttp obligation progress o634 "<evidence>"` every 2 h; receipt once READY is checked.

## Next step
See the last lines of this file (kept current).
