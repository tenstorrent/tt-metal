**Task #1405: text-only prompt default for ErosMax and Mystic start-picture jobs. Part A landed; the length rows are in and nothing was narrowed; Mystic as served (one pass of 4) misses and nothing landed for it.**

**A. Landed on ltx-rt**
- Commit [f0920c13c067](https://github.com/tenstorrent/tt-metal/commit/f0920c13c0670a170ab52df4b971500092d69205), landed 04:31 PST 12-06. The two-pass text-only defaults (ErosMax and Mystic 8 + 3, ErosMax 4 + 3, ErosMax first+last 3 + 1) now hold only when the small pass runs at scale 2/3 with the learned upscaler, the settings their rows were measured with. Any other scale or upscaler keeps its picture in the prompt. The off switch is unchanged: `MINIMAX_H3_PROMPT_KEYFRAMES=1`.
- CPU tests: the test file passes (149 passed); its 6 new rows fail on the commit before. Independent review: pass.
- Head test, blx04 job 267 on that exact head: all 9 compared clips come out equal by hash to the clips measured before (the 6 required ones among them), and a request at another scale keeps its picture in the prompt.
- Sulphur was told. Its reply: every job it sends sets the key itself, so this changes nothing it serves.

**B. Lengths 4, 6, 8 and 15 s (8 small + 3 full forwards, 1344x768, hedgehog start picture, seeds 42 and 43, same noise)**

Text alone against the picture in the prompt, 2-seed means. Flicker: negative is better for text alone. Jobs: blx04 271 (ErosMax) and 273 (Mystic), on the landed head.

| Model | Length | Background kept (text / picture) | Fur flicker | Sign-text flicker | Leaves flicker | Seconds a clip (picture / text) | Verdict by the written rule |
|---|---|---|---|---|---|---|---|
| ErosMax | 4 s | 0.865 / 0.869 | -7.3% | -1.8% | +5.2% | 7.21 / 8.65 | MISS (leaves) |
| ErosMax | 6 s | 0.860 / 0.854 | -21.7% | +3.5% | +5.9% | 9.23 / 9.23 | MISS (sign text, leaves) |
| ErosMax | 8 s | 0.855 / 0.857 | -7.8% | -3.6% | +4.8% | 10.95 / 10.46 | MISS (leaves) |
| ErosMax | 15 s | 0.539 / 0.194 | -27.4% | -29.9% | -58.0% | 25.24 / 24.74 | OPEN (all four lines hold) |
| Mystic | 4 s | 0.873 / 0.549 | -69.9% | -91.8% | -93.6% | 7.33 / 7.03 | OPEN (all four lines hold) |
| Mystic | 6 s | 0.855 / 0.598 | -59.0% | -70.5% | -85.7% | 9.21 / 9.33 | PASSES |
| Mystic | 8 s | 0.677 / 0.539 | -30.9% | -10.0% | -21.7% | 11.25 / 10.69 | OPEN (all four lines hold) |
| Mystic | 15 s | 0.218 / 0.182 | -22.3% | -27.3% | -27.1% | 25.19 / 25.05 | OPEN (all four lines hold) |

- The rule (written at 03:14 PST, before any clip): text alone must keep as much background and must not flicker 3% or more above the picture arm in any of three windows. OPEN means the numbers hold but the look found a measuring window that no longer sits on the same scene in both arms at the last frame, or a fault only text alone has.
- **Nothing was narrowed.** ErosMax at 4, 6 and 8 s misses the rule as written: leaves flicker is 4.8% to 5.9% higher with text alone (6 s also sign text, +3.5%). The gap is about 0.014 grey levels on a flicker of about 0.3, inside the picture arm's own spread between seeds; fur flicker is lower, the background is kept the same and the clips look nearly identical. On these numbers the coordinator decided at 05:15 PST to keep text alone at every length. The commit that would give these three lengths their picture back was built and is kept unpushed as local tag `archive/t1405-lengths-narrowing` (f1bfedcc79a4), should you want it.
- ErosMax 15 s: text alone is clearly better (the picture arm repaints the background: kept 0.19 against 0.54). It is OPEN only because, at the last frame of seed 42, two windows sit on different content in the two arms.
- Mystic 8 s, faults only text alone has: seed 42 a small grey object behind the hedgehog at frame 96 and the left-hand flowers lost; seed 43 a '$' added to the price card from frame 96.
- The Mystic rows are the tree's 8 + 3 cell. No served request reaches it today: serving has run Mystic in one pass since 12:39 PST 12-05 (sulphur's commit [c8a6387c4](https://github.com/smartonTT/ltx-server/commit/c8a6387c4)).
- Sulphur got the ErosMax rows (note 8907db5615a72c7e, 05:40 PST): nothing for serving to change.

**C. Mystic as served: one pass of 4 Euler forwards, 10 s 1344x768, seeds 42, 43, 44, same noise (blx04 job 276)**

Text alone **misses**. Nothing landed and nothing was sent to sulphur; the coordinator decides. My pick: leave Mystic one pass as it is, with the picture in the prompt.
- Orbit scene (woman and yak), by numbers: at frame 120 the clip is 15.06 grey levels darker than the start picture with text alone against 12.04 with the picture in the prompt; that is 3.02 darker where 2.0 is allowed, on all 3 seeds. Background kept is 0.265 against 0.285. Detail, flicker, motion and faces hold (all 30 face crops whole in both arms). VBench dynamic_degree is 1.00 against 1.00.
- Hedgehog scene: every number holds (background kept 0.304 against 0.210; fur flicker -30.1%, sign text -8.9%, leaves -38.2%; frame 120 is 4.90 grey levels darker than the picture against 8.33). The look finds faults only text alone has: seed 42 the banner's 'Home & Garden' line garbled from frame 181; seed 44 a plant leaf in front of the sign's right edge from frame 121 and a lighter background. The rule counts that as a miss for a landing.
- Seconds a clip, picture / text: hedgehog 9.72 / 9.47; orbit 9.56 / 9.41 (seeds 43 and 44; seed 42 is each arm's first clip of the process and is left out).
- Reference, TT Console's 10 s hedgehog row (the chat's data, not re-measured): background kept 0.64 / 0.62 / 0.84. There is no TT Console clip of the orbit scene.

**model card:** [10Eros-Max](https://huggingface.co/TenStrip/10Eros-Max) read. Card: first pass at 0.4 to 0.6 MP (ours 896x512 = 0.46 MP); LCM/simple with 8 to 12 steps (ours 8 small LCM + 3 full; the 4 + 3 and 3 + 1 shapes use fewer and have their own rows in task #1385); an upscale pass "is still optimal" (ours two passes with the learned upscaler; the card names no upscaler file); 10% VSA or 13% SLA sparsity on all blocks from 0.2 (our sparsity was not checked or changed here). The card states no pixel sizes, shift, CFG or start-picture prompt form. The card's ComfyUI workflow was not fetched in this task. The Mystic page on civitai answers 403 without a login: nothing is reported from it.
**sources:** read in this task: the ErosMax card, sulphur's ltx-server at github/main b95356c60 (read only, for what a Mystic 4-step job sends) and the tree's `policy.py`. The base model's official repo and papers were not re-read: this task changes no model math and makes no vendor claim beyond the card lines above.
**reconcile** (seed 43 clips, seconds): ErosMax 15 s text: 8 small 9.64 + 3 full 12.34 + prompt 0.19 + picture encode 0.18 + audio 0.38 + decode 1.88 = 24.61; whole clip 24.74; residue 0.13 between the stages. ErosMax 15 s picture: 9.86 + 12.48 + 0.01 set-up + 0.33 + 0.18 + 0.38 + 1.88 = 25.12; whole 25.24; residue 0.12. ErosMax 4 s text: 4.03 + 2.37 + 0.85 set-up + 0.19 + 0.18 + 0.38 + 0.60 = 8.61; whole 8.65; residue 0.04 (the 0.85 s set-up is why this clip reads slower than its picture arm). Mystic one pass, hedgehog, text: 4 full 7.43 + 0.04 set-up + 0.19 + 0.08 + 0.38 + 1.29 = 9.41; whole 9.48; residue 0.06. Every other clip's line is in the table and section files.
**gap:** not changed by this task. The 10 s first+last ErosMax clip of 3 + 1 forwards with text alone read 6.91 s in head-test job 267, against the 8.0 s target (one clip of a test job, not a timing run).
**conclusion:** ErosMax 8 + 3 text alone: misses its rule at 4, 6 and 8 s by a margin inside the seed spread, holds by numbers at 15 s; kept as the default at every length by the coordinator's decision. Mystic 8 + 3 text alone: passes at 6 s, holds by numbers and is open by the look at 4, 8 and 15 s; kept. Mystic one pass of 4 text alone: misses; not landed. Narrowed in the tree: only part A's scale and upscaler.

**Not covered**
- 2 seeds a length (3 for part C), one scene for the lengths, only 1344x768. The looks were read by an AI.
- One timed clip an arm a length, with the host loaded (load about 100 or more): the seconds are for reading the two prompt forms beside each other, not a benchmark.
- No TT Console clip at 4, 6, 8 or 15 s, or of the orbit scene.
- Orbit scene: the subject tracker's best match sat on the edge of its search range at frame 120 in 5 of 6 clips (told in the rows; it decides no line).
- The Mystic rule file took two dated additions (04:14 and 04:16 PST: the face-crop line the coordinator asked for, and a corrected date), both before any part C clip existed (job 276 was submitted at 04:40 PST). The hash in the notes (76e8ae82...) is of its first 110 lines; the file as it stands is 337d4ec4...

**Files and notes**
- Table: `/home/smarton/fasth3/private/blur-textonly/lengths/TABLE-LENGTHS.txt`. Pairs (picture in prompt left, text alone right): `/home/smarton/fasth3/private/blur-textonly/lengths/pairs/` (16 clips) and `/home/smarton/fasth3/private/blur-textonly/mystic4/pairs/` (6 clips). Rules: `lengths/RULE-LENGTHS.txt` and `mystic4/RULE-MYSTIC4.txt` in the same folder.
- Notes, PST 12-06: `ROWS lengths-rule` 03:14; `ROWS mystic4-served-shape` 04:01; `ROWS mystic4-rule` 04:07; `landed:` 04:31; `ROWS lengths ErosMax 15s / 4s / 8s / 6s` 04:47 (their "narrowing commit follows" is superseded by `lengths-decision-applied`, 05:39); `ROWS lengths Mystic 15s / 4s / 8s / 6s` 05:39; `ROWS sulphur-note lengths erosmax` 05:40; `ROWS mystic4 hedgehog` and `ROWS mystic4 orbit` 05:43; `ROWS mystic4-motion` 05:50.
- Nothing of this task still runs: no broker job, and the two exabox scoring jobs (259706, 259709, CPU only) ended at 05:45 and 05:49 PST.
