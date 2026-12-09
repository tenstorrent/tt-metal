# Task 1595 notes (harness: correction #4346 follow-up)

Run 6031, dispatched 00:48 EST 12-09. Harness repo commits: 1c40dd27 (limit-cites pattern), then the wording commit
(lanes list, worker and coordinator wording, template header, last-resort lines, reason lint in one call, serve-stale).

## Done
- spill-proof: checks ran on yyz2-c31u02 (state/runs/6031/checks.log, tip ba296b215de6, rc 0). yyz2-d30u08 and
  yyz2-c21u08 are on the list but not usable yet (pre-check rc 75, no stage): coordinator follow-up.
- note-reply: reply 8a45c6cf371550d3 to ttproject note d2a9f266b2b81171 (about 00:56 EST).
- upstream-acks: 6a536d8234294b50, 363dab07f3d88f78, e3f898d8023f64ad, 4947209fd61e0f66 (about 00:54 EST).
- limit-cites: commit 1c40dd27, 20 hits to 6.
- Worker prompt bytes before update 3: 1191 added, 1280 removed (46379 to 46290).
- Live lint hits: tasks 1589 and 1557 (no `blx04 reason:` line).
- No Slack send tool in this worker session on blx04 (ToolSearch 'slack' finds none; glean MCP needs sign-in).

## Left (in order)
1. Update of 01:04 EST (msg 4379, 4377): lanes first; f201 once READY; f202 and om-f3-gbh02 preemptable only in idle
   windows under the msg-4379 exception; f301, f101 none; f102 after Quad's word; exabox a bonus, never a wait; blx04
   the dev box, one FastH3 job at a time. 'the rest to exabox' in the blx04 check becomes 'the rest to a READY lane'.
   One line: reboot or power cycle through the BMC bot on Slack, never our own reset, never a personal token on a lab host.
   Keep worker.md bytes removed >= added.
2. landed-watch clause: 'move the serve name or name the open validation task'.
3. Tests: bin/tests/test_fasth3_serve_stale.py; held tasks in test_reason_lint; lanes file; limit-cites pattern.
4. schedules.json: fasth3-blx04-reason-lint and fasth3-serve-stale, every 30m.
5. Commit by file name, tp-commit --check, ttp note, result.json with the five cells.
