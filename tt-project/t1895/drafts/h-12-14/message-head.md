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
