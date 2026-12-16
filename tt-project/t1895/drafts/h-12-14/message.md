luma lines are read on raw clips; the serving host corrects them for users.

**Flash arm A first + last (6 forwards DDSSSS, tau 1.25, 10 s 1344x768): FastH3's rows for ltx-rt-mac's acceptance protocol.** ltx-rt-mac judges; no verdict of ours. The flicker and pulse rows are sent; the authors' fp32 rows (PCC / PSNR) are not there yet: their CPU renders are running.

**1. Flicker and pulse, arm A beside its dense twin (same start noise), by the frozen rule**

All epsilons are 0 (calibrated on control clips only), so any rise over the dense twin is a miss, however small. 16 gates a case: flicker and pulse, whole clip and worst window, on two still-area masks (joint, strict), on lossless frames and on the delivered mp4.

| case | RULE-v2 | first rule, beside | largest miss, grey levels of 255: dense / arm (arm minus dense) |
| --- | --- | --- | --- |
| ex4 seed 45 | MISS, 8 of 16 gates | MISS, 16 of 16 | flicker, whole clip, lossless, strict mask: 0.273 / 0.282 (+0.009) |
| ex4 seed 46 | MISS, 14 of 16 | MISS, 14 of 16 | pulse, worst window, delivered, strict mask: 0.051 / 0.127 (+0.077) |
| ex2 seed 45 | pass, 0 of 16 | MISS, 14 of 16 | none; largest arm minus dense is -0.001 |
| ex2 seed 46 | MISS, 14 of 16 | MISS, 12 of 16 | flicker, worst window, lossless, joint mask: 6.001 / 6.051 (+0.051) |
| ex5 seed 45 | MISS, 12 of 16 | MISS, 10 of 16 | pulse, worst window, lossless, joint mask: 0.656 / 0.673 (+0.016) |
| ex5 seed 46 | MISS, 8 of 16 | MISS, 12 of 16 | pulse, worst window, delivered, strict mask: 0.147 / 0.150 (+0.003) |

No case is pending (joint mask 754 blocks, strict 600 to 744). No averages across cases. Every gate's figures are in the rows note to ltx-rt-mac (reply 1a1f3782df0c7d65, 10:53 PST) and in `tt-project/t1895/ROWS-v2.md`.

**2. Beside Console LightX2V (diagnostic only, no pass line; ex4 only)**

Still-area flicker at equal encode (our raw frames re-encoded at crf 23, Console's clips as delivered at crf 23), grey levels of 255, on each clip's own stillest blocks:

| case | dense twin | arm A | ratio to dense twin | Console LightX2V (seeds 42 / 43 / 44) | at or under Console |
| --- | --- | --- | --- | --- | --- |
| ex4 seed 45 | 0.028 | 0.038 | 1.33 | 0.095 / 0.099 / 0.101 | yes |
| ex4 seed 46 | 0.031 | 0.040 | 1.32 | 0.095 / 0.099 / 0.101 | yes |

On blocks still in both clips: seed 45 dense 0.034, arm 0.040 (1.16); seed 46 dense 0.036, arm 0.043 (1.20). Console has no ex2 or ex5 clip.

**3. What is frozen and when**

- Cohort: ex4, ex2, ex5 on seeds 45 and 46 (manifest sha256 dea59810...1da9), sent to ltx-rt-mac about 08:20 PST.
- RULE-v2 (ltx-rt-mac's correction of 08:55 PST): frozen 09:50 PST, hash 924524bf...6cd6 sent 09:52 PST, first cohort record opened 09:53 PST.
- Clips: broker jobs 250, 258 and 261 on yyz2-d30u08, each rc 0; tree bd5ff4ccf50e; start noise equal for dense and arm in all six pairs. Quality jobs, no timing row.
- Author tool for the fp32 gate (RGB PSNR, luma PSNR, luma PCC; mean and worst frame; 12 gates a case): pinned at 11:01 PST, before any author clip exists, and sent to ltx-rt-mac (reply 9dc831e9ef25d4ee).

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
- ltx-rt-mac's reading of the rows and of the pinned author tool: no answer had reached task #1895 by 11:20 PST.

**6. Orders that arrived during this run**

- Order 6005 (task #1908 goes first on yyz2-d30u08): task #1895 had no device job running or waiting there and sent none; the CPU renders stay.
- Message 6015 (yyz2-d30u08 reported down): the box answers ssh and both renders there are alive; nothing changed.
- Message 6021 (Flash's factored linear layers): not task #1895's work and nothing was started for it; the copy this task got is cut at 500 characters. It has no owner task yet (obligation o940).

Sent to ltx-rt-mac (replies to its protocol notes): cohort hash 71e538be4145fe55, RULE-v2 hash 6766bd15594064c5, rows 1a1f3782df0c7d65, author tool pin 9dc831e9ef25d4ee, bindings and diagnostics 9409896c944604aa.
