<!-- Task 2017: draft of the final chat answer (result.json `message`). Fill the {...} parts from judge-lane.txt, lane.state and broker/q*.rec; re-read the tip first. -->
Review of the three ltx-rt commits after serve line c24324150f4f (task #2017): all three pass, two with findings that do not block.

**serve line may move to 4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d: {yes|no}**

Device proof: yyz2-c21u08, broker job(s) {ids}, on a tree of [4f60c90b109a](https://github.com/tenstorrent/tt-metal/commit/4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d) (build 91b739f8f40b), seed 42, same noise per cell. Both cells: key unset → LCM step on the device; `=1` → on the device; `=0` → on the host; {pictures and sound of unset equal those of =1: yes|no}; no errors.

1. [1fc7ecd1a7bc](https://github.com/tenstorrent/tt-metal/commit/1fc7ecd1a7bc3720bedd93d061c22eaa8557e09b) (ErosMax picker 4 + 3, first + last, 10 s): **pass**
   - The diff holds only the entry, its comment and its test. The entry's keys match the job serving sends for this cell and no other served job. The test fails with the entry removed, and with its length widened. Checks pass on the head.
   - Evidence in task #1971's records, made with the key set by env on ancestor trees: 11.52 → 10.98 s in both job orders; CPU motion 0.99368 on / 0.99372 off (bar 0.99350); CPU background 0.97586 on / 0.97556 off (bar 0.97467); loudness inside its bars; pictures equal on 3 of 3 seeds.
   - Findings: still-quarter flicker on seed 43 is +0.011 against a bar of 0.004 (2.75 times; task #1971 flagged it at 11:35 PST and the cell landed on the go of message id 6722). The background row is on against off of the same recipe; there is no row against dense full-resolution steps. Motion passes by 0.00018.
2. [a24e689d67af](https://github.com/tenstorrent/tt-metal/commit/a24e689d67af0b204bd573d3baebef084fadcdc0) (ErosMax 8 + 3 start frame, web default, 6 s): **pass**
   - The diff holds only the entry, its comment and its test line. Keys match serving's 6 s web-default start-frame job and no other. The test fails with the entry removed. Checks pass on the head.
   - Evidence in task #1971's records: 8.70 → 7.92 s and 8.63 → 7.83 s (the 0.78 s holds in both orders); CPU motion 0.99306 on / 0.99305 off (bar 0.99287); background consistency 0.9665 on / 0.9688 off (bar 0.9624, device scorer only); loudness inside its bars; pictures equal on 3 of 3 seeds.
   - Findings: hair share at frame 120 on seed 43 is -0.070 against a bar of 0.034 (2.06 times; flagged 11:35 PST, no answer on record). Test gap: the test still passes when the entry is widened to every length, so a later edit could turn on the 5 s web-default job, which was not judged, unnoticed. No row against dense. The device scorer asked for a CPU rescore of dynamic_degree on seed 42 and none exists.
3. [4f60c90b109a](https://github.com/tenstorrent/tt-metal/commit/4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d) (test only): **pass**
   - policy.py changes are comments only. The new test passes its 4 cases and fails with a row removed from the table. Checks pass on this head. No device job needed.

Cuts (lines the changes do not need): the measurement prose in the two policy comments ("0.52 s shorter in both job orders, VBench, ..." and "0.78 s shorter in both job orders, the same lines") belongs in the commit message; the test's docstring grows by a clause with each cell.

Follow-ups filed: negative test cases for the 8 + 3 start-frame entry at 5 s and 10 s; seeds 45-50 on the two lines over 1.5 times their bars; the CPU rescore of dynamic_degree for the 6 s cell on seed 42.
