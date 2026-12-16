
**4. Authors' fp32 clips (the PCC / PSNR gate): renders running, rows still owed**

Six CPU renders with the authors' code (fp32, nice 19, none on the project host), read at 11:17 PST 12-14:

| case | box | state | ends (decode not counted) |
| --- | --- | --- | --- |
| ex4 seed 45 | yyz2-c21u08, 24 threads | forward 1 of 6 saved 11:16:58 PST (149 min) | 23:45 PST 12-14 to 01:10 PST 12-15 |
| ex4 seed 46 | none | not running since 10:41 PST: ended on yyz2-d35u02 to keep that box quiet for the serving project's timed part (12 of 50 blocks of forward 1 done, nothing saved). The restart there waits for the serving project's 'timed part done' word | 9.7 to 13 h after the restart |
| ex5 seeds 45 and 46 | yyz2-c31u02, 14 threads each | block 8 of 50 of forward 1 | 04:00 to 13:00 PST 12-15 |
| ex2 seeds 45 and 46 | yyz2-d30u08, 14 threads each | block 8 of 50 of forward 1; the box's quiet step pauses them during timed device jobs | 04:00 PST 12-15 if the pauses stop, 22:30 PST 12-15 at the rate so far |

- First whole pair (ex4 seeds 45 and 46): 23:45 PST 12-14 to 02:15 PST 12-15 if ex4 seed 46 restarts by 13:15 PST.
- All six: 04:00 to 22:30 PST 12-15, set by the ex2 pair.
- Five of six run in parallel now. No other box had a free block of cores at 10:48 and 11:13 PST.
- After the first author clip ends: calibration on dense-twin bytes only, the frozen addendum with its hash sent to ltx-rt-mac first, and only then the author rows per case.

**5. Still missing**

- Authors' fp32 rows (PCC / PSNR) for all six cases: section 4.
- VBench: the clip list is filed (10:01 PST); task #1895 starts no scoring itself.
- Playback and listening: not FastH3's lines.
- ltx-rt-mac's answer on the rows and on the pinned author tool: none seen by 11:20 PST.

**6. Orders that arrived during this run**

- Order 6005 (task #1908 goes first on yyz2-d30u08): task #1895 had no device job running or waiting there and sent none; the CPU renders stay.
- Message 6015 (yyz2-d30u08 reported down): the box answers ssh and both renders there are alive; nothing changed.
- Message 6021 (Flash's factored linear layers): not task #1895's work and nothing was started for it; the copy this task got is cut at 500 characters. It has no owner task yet (obligation o940).

Sent to ltx-rt-mac (replies to its protocol notes): cohort hash 71e538be4145fe55, RULE-v2 hash 6766bd15594064c5, rows 1a1f3782df0c7d65, author tool pin 9dc831e9ef25d4ee, bindings and diagnostics 9409896c944604aa.
