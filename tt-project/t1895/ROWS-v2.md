# Task 1895: rows by RULE-v2, Flash arm A (first + last frame), six cases

Written about 10:10 PST 2026-12-14 (run 7447, helper). Figures are luma grey levels of 255. No verdict from FastH3:
ltx-rt-mac judges. Cases are never averaged. luma lines are read on raw clips; the serving host corrects them for users.

- Rule: `RULE-v2.json` sha256 924524bfee8ab1291048beb63015ce4e27da0a9839bed9ed701e4fcc21ee6cd6 (version 2, all epsilons 0), tool `acc1895v2.py` 7388edfc...8be8;
  box copies have the same hashes. First rule `RULE.json` bb774f6c...8887 (`acc1895.py`) is run beside it.
- Protocol SHA256 0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5. MANIFEST sha256
  dea5981011cd0b91fa0f5560633f2368709a6d568b96b2b955941d548c141da9 (ex4, ex2, ex5 x seeds 45, 46).
- Arm A (clip suffix `-d0`): Flash, 243 frames 1344x768, 6 forwards, schedule DDSSSS. Dense twin D (`-d5`): 6 dense
  forwards from the same noise.
- Chronology: RULE-v2 hash sent 09:52 PST (reply 6766bd15594064c5). First cohort record opened 09:53 PST (job records
  09:53:08, first sidecar 09:54). Rows by RULE-v2 09:54:49-09:56:39 PST (box load 7.84 before, 5.71 at the end), by
  the first rule 09:56:47-09:57:27 PST (5.68 before, 5.20 at the end). Quality rows, no timing.
- Decoder: PyAV 17.1.0 (libavcodec 62.28.101, libswscale 9.5.101) frame.to_ndarray(format='rgb24'), default conversion; numpy 1.26.4.
- Gates: X = F (flicker) or P (pulse); `X_full(A) - X_full(D) <= 0` and `max_w X_A(w) - max_w X_D(w) <= 0`, per mask
  (joint, strict) and representation (lossless frames, delivered mp4): 16 gates a case. One miss = case MISS.

## Case lines

| case | RULE-v2 | gates missed | joint / strict blocks | first rule | first-rule checks missed | first-rule strict blocks |
| --- | --- | --- | --- | --- | --- | --- |
| ex4-s45 | MISS | 8 of 16 | 754 / 611 | MISS | 16 of 16 | 638 |
| ex4-s46 | MISS | 14 of 16 | 754 / 600 | MISS | 14 of 16 | 630 |
| ex2-s45 | pass | 0 of 16 | 754 / 744 | MISS | 14 of 16 | 746 |
| ex2-s46 | MISS | 14 of 16 | 754 / 741 | MISS | 12 of 16 | 745 |
| ex5-s45 (*) | MISS | 12 of 16 | 754 / 730 | MISS | 10 of 16 | 727 |
| ex5-s46 (*) | MISS | 8 of 16 | 754 / 738 | MISS | 12 of 16 | 739 |

No case is PENDING: every file was there and no strict mask is empty. (*) job ex5r's `.libs` list is not byte-equal
to the other two (one extra line, `/usr/bin/sleep`): see Identity. The first rule compares each worst window on the
same window (stricter) and uses its own statistics, so its figures differ from RULE-v2's.

## Gates per case

`same window` = max over windows of (A - D) on the same window: diagnostic, no pass line (the first rule's figure).

### ex4-s45: MISS (8 of 16 gates missed); first rule: MISS (16 of 16)

Mask blocks: joint 754, strict 611. Rows sha256 2f87a54ce79bb3cf... Own stillest blocks F_full (no pass line):
lossless dense 0.2723 arm 0.3019; delivered dense 0.0523 arm 0.0631.

| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | joint | F_full | 0.2999 | 0.3072 | +0.0073 | 1.024 | 0 | MISS |  |
| lossless | joint | F_worst | 0.3196 | 0.3251 | +0.0055 | 1.017 | 0 | MISS | +0.0162 |
| lossless | joint | P_full | 0.1039 | 0.0785 | -0.0254 | 0.756 | 0 | pass |  |
| lossless | joint | P_worst | 0.1292 | 0.1002 | -0.0290 | 0.775 | 0 | pass | -0.0149 |
| lossless | strict | F_full | 0.2729 | 0.2820 | +0.0091 | 1.033 | 0 | MISS |  |
| lossless | strict | F_worst | 0.2924 | 0.3000 | +0.0075 | 1.026 | 0 | MISS | +0.0201 |
| lossless | strict | P_full | 0.1026 | 0.0794 | -0.0232 | 0.774 | 0 | pass |  |
| lossless | strict | P_worst | 0.1281 | 0.1036 | -0.0245 | 0.809 | 0 | pass | -0.0134 |
| delivered | joint | F_full | 0.0570 | 0.0633 | +0.0063 | 1.110 | 0 | MISS |  |
| delivered | joint | F_worst | 0.0838 | 0.0896 | +0.0058 | 1.070 | 0 | MISS | +0.0165 |
| delivered | joint | P_full | 0.0294 | 0.0252 | -0.0042 | 0.856 | 0 | pass |  |
| delivered | joint | P_worst | 0.0454 | 0.0395 | -0.0059 | 0.870 | 0 | pass | +0.0068 |
| delivered | strict | F_full | 0.0529 | 0.0597 | +0.0068 | 1.128 | 0 | MISS |  |
| delivered | strict | F_worst | 0.0773 | 0.0842 | +0.0069 | 1.089 | 0 | MISS | +0.0152 |
| delivered | strict | P_full | 0.0299 | 0.0260 | -0.0039 | 0.871 | 0 | pass |  |
| delivered | strict | P_worst | 0.0459 | 0.0411 | -0.0048 | 0.895 | 0 | pass | +0.0071 |

### ex4-s46: MISS (14 of 16 gates missed); first rule: MISS (14 of 16)

Mask blocks: joint 754, strict 600. Rows sha256 09dc346c3243db7d... Own stillest blocks F_full (no pass line):
lossless dense 0.2655 arm 0.3045; delivered dense 0.0542 arm 0.0647.

| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | joint | F_full | 0.2967 | 0.3066 | +0.0099 | 1.033 | 0 | MISS |  |
| lossless | joint | F_worst | 0.3144 | 0.3430 | +0.0286 | 1.091 | 0 | MISS | +0.0363 |
| lossless | joint | P_full | 0.1118 | 0.0902 | -0.0216 | 0.807 | 0 | pass |  |
| lossless | joint | P_worst | 0.1367 | 0.1457 | +0.0090 | 1.066 | 0 | MISS | +0.0216 |
| lossless | strict | F_full | 0.2687 | 0.2820 | +0.0132 | 1.049 | 0 | MISS |  |
| lossless | strict | F_worst | 0.2859 | 0.3223 | +0.0364 | 1.127 | 0 | MISS | +0.0427 |
| lossless | strict | P_full | 0.1064 | 0.0904 | -0.0160 | 0.849 | 0 | pass |  |
| lossless | strict | P_worst | 0.1306 | 0.1557 | +0.0251 | 1.192 | 0 | MISS | +0.0354 |
| delivered | joint | F_full | 0.0591 | 0.0649 | +0.0058 | 1.098 | 0 | MISS |  |
| delivered | joint | F_worst | 0.0840 | 0.0889 | +0.0049 | 1.058 | 0 | MISS | +0.0439 |
| delivered | joint | P_full | 0.0315 | 0.0446 | +0.0130 | 1.414 | 0 | MISS |  |
| delivered | joint | P_worst | 0.0504 | 0.1108 | +0.0604 | 2.199 | 0 | MISS | +0.0976 |
| delivered | strict | F_full | 0.0554 | 0.0607 | +0.0052 | 1.094 | 0 | MISS |  |
| delivered | strict | F_worst | 0.0787 | 0.0924 | +0.0138 | 1.175 | 0 | MISS | +0.0509 |
| delivered | strict | P_full | 0.0307 | 0.0485 | +0.0178 | 1.580 | 0 | MISS |  |
| delivered | strict | P_worst | 0.0505 | 0.1273 | +0.0769 | 2.523 | 0 | MISS | +0.1151 |

### ex2-s45: pass (0 of 16 gates missed); first rule: MISS (14 of 16)

Mask blocks: joint 754, strict 744. Rows sha256 17da98e6f0806093... Own stillest blocks F_full (no pass line):
lossless dense 1.2407 arm 1.2599; delivered dense 1.2589 arm 1.2785.

| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | joint | F_full | 1.2445 | 1.2423 | -0.0022 | 0.998 | 0 | pass |  |
| lossless | joint | F_worst | 1.6803 | 1.6750 | -0.0052 | 0.997 | 0 | pass | +0.0429 |
| lossless | joint | P_full | 0.2384 | 0.2036 | -0.0349 | 0.854 | 0 | pass |  |
| lossless | joint | P_worst | 0.4622 | 0.3258 | -0.1364 | 0.705 | 0 | pass | +0.0321 |
| lossless | strict | F_full | 1.2287 | 1.2264 | -0.0024 | 0.998 | 0 | pass |  |
| lossless | strict | F_worst | 1.6598 | 1.6541 | -0.0057 | 0.997 | 0 | pass | +0.0455 |
| lossless | strict | P_full | 0.2358 | 0.2028 | -0.0329 | 0.860 | 0 | pass |  |
| lossless | strict | P_worst | 0.4653 | 0.3308 | -0.1346 | 0.711 | 0 | pass | +0.0310 |
| delivered | joint | F_full | 1.2634 | 1.2621 | -0.0013 | 0.999 | 0 | pass |  |
| delivered | joint | F_worst | 1.7037 | 1.6810 | -0.0227 | 0.987 | 0 | pass | +0.0471 |
| delivered | joint | P_full | 0.2206 | 0.1810 | -0.0396 | 0.820 | 0 | pass |  |
| delivered | joint | P_worst | 0.4463 | 0.3038 | -0.1425 | 0.681 | 0 | pass | +0.0301 |
| delivered | strict | F_full | 1.2442 | 1.2429 | -0.0012 | 0.999 | 0 | pass |  |
| delivered | strict | F_worst | 1.6811 | 1.6575 | -0.0236 | 0.986 | 0 | pass | +0.0486 |
| delivered | strict | P_full | 0.2177 | 0.1802 | -0.0375 | 0.828 | 0 | pass |  |
| delivered | strict | P_worst | 0.4492 | 0.3087 | -0.1405 | 0.687 | 0 | pass | +0.0326 |

### ex2-s46: MISS (14 of 16 gates missed); first rule: MISS (12 of 16)

Mask blocks: joint 754, strict 741. Rows sha256 b0c4b0bce2805121... Own stillest blocks F_full (no pass line):
lossless dense 2.6763 arm 2.6839; delivered dense 2.8236 arm 2.8335.

| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | joint | F_full | 2.6572 | 2.6792 | +0.0219 | 1.008 | 0 | MISS |  |
| lossless | joint | F_worst | 6.0008 | 6.0514 | +0.0506 | 1.008 | 0 | MISS | +0.0804 |
| lossless | joint | P_full | 0.2711 | 0.2663 | -0.0048 | 0.982 | 0 | pass |  |
| lossless | joint | P_worst | 0.5849 | 0.6252 | +0.0403 | 1.069 | 0 | MISS | +0.0621 |
| lossless | strict | F_full | 2.6361 | 2.6592 | +0.0230 | 1.009 | 0 | MISS |  |
| lossless | strict | F_worst | 5.9660 | 6.0165 | +0.0505 | 1.008 | 0 | MISS | +0.0846 |
| lossless | strict | P_full | 0.2660 | 0.2626 | -0.0034 | 0.987 | 0 | pass |  |
| lossless | strict | P_worst | 0.5681 | 0.6127 | +0.0447 | 1.079 | 0 | MISS | +0.0654 |
| delivered | joint | F_full | 2.8044 | 2.8292 | +0.0248 | 1.009 | 0 | MISS |  |
| delivered | joint | F_worst | 6.1828 | 6.2302 | +0.0475 | 1.008 | 0 | MISS | +0.0873 |
| delivered | joint | P_full | 0.2383 | 0.2399 | +0.0016 | 1.007 | 0 | MISS |  |
| delivered | joint | P_worst | 0.5639 | 0.6094 | +0.0455 | 1.081 | 0 | MISS | +0.0707 |
| delivered | strict | F_full | 2.7820 | 2.8076 | +0.0256 | 1.009 | 0 | MISS |  |
| delivered | strict | F_worst | 6.1461 | 6.1935 | +0.0474 | 1.008 | 0 | MISS | +0.0867 |
| delivered | strict | P_full | 0.2321 | 0.2353 | +0.0032 | 1.014 | 0 | MISS |  |
| delivered | strict | P_worst | 0.5461 | 0.5954 | +0.0492 | 1.090 | 0 | MISS | +0.0745 |

### ex5-s45: MISS (12 of 16 gates missed); first rule: MISS (10 of 16)

Mask blocks: joint 754, strict 730. Rows sha256 0ee00ddf40b5f9cc... Own stillest blocks F_full (no pass line):
lossless dense 1.6357 arm 1.6863; delivered dense 1.7511 arm 1.8014.

| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | joint | F_full | 1.6307 | 1.6392 | +0.0084 | 1.005 | 0 | MISS |  |
| lossless | joint | F_worst | 3.8872 | 3.8376 | -0.0496 | 0.987 | 0 | pass | +0.0836 |
| lossless | joint | P_full | 0.2726 | 0.2774 | +0.0048 | 1.017 | 0 | MISS |  |
| lossless | joint | P_worst | 0.6564 | 0.6725 | +0.0161 | 1.025 | 0 | MISS | +0.0386 |
| lossless | strict | F_full | 1.6185 | 1.6265 | +0.0080 | 1.005 | 0 | MISS |  |
| lossless | strict | F_worst | 3.8306 | 3.7817 | -0.0489 | 0.987 | 0 | pass | +0.0857 |
| lossless | strict | P_full | 0.2773 | 0.2809 | +0.0036 | 1.013 | 0 | MISS |  |
| lossless | strict | P_worst | 0.6737 | 0.6860 | +0.0122 | 1.018 | 0 | MISS | +0.0393 |
| delivered | joint | F_full | 1.7466 | 1.7539 | +0.0073 | 1.004 | 0 | MISS |  |
| delivered | joint | F_worst | 4.0773 | 4.0195 | -0.0578 | 0.986 | 0 | pass | +0.0891 |
| delivered | joint | P_full | 0.2475 | 0.2521 | +0.0046 | 1.019 | 0 | MISS |  |
| delivered | joint | P_worst | 0.6540 | 0.6689 | +0.0149 | 1.023 | 0 | MISS | +0.0413 |
| delivered | strict | F_full | 1.7322 | 1.7391 | +0.0069 | 1.004 | 0 | MISS |  |
| delivered | strict | F_worst | 4.0205 | 3.9639 | -0.0566 | 0.986 | 0 | pass | +0.0913 |
| delivered | strict | P_full | 0.2526 | 0.2560 | +0.0033 | 1.013 | 0 | MISS |  |
| delivered | strict | P_worst | 0.6715 | 0.6823 | +0.0109 | 1.016 | 0 | MISS | +0.0424 |

### ex5-s46: MISS (8 of 16 gates missed); first rule: MISS (12 of 16)

Mask blocks: joint 754, strict 738. Rows sha256 fb97dd34b0501568... Own stillest blocks F_full (no pass line):
lossless dense 2.0167 arm 1.9940; delivered dense 2.1556 arm 2.1200.

| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | joint | F_full | 2.0087 | 1.9883 | -0.0204 | 0.990 | 0 | pass |  |
| lossless | joint | F_worst | 4.1952 | 4.0784 | -0.1168 | 0.972 | 0 | pass | +0.0513 |
| lossless | joint | P_full | 0.1669 | 0.1671 | +0.0003 | 1.002 | 0 | MISS |  |
| lossless | joint | P_worst | 0.2244 | 0.2262 | +0.0019 | 1.008 | 0 | MISS | +0.0197 |
| lossless | strict | F_full | 2.0092 | 1.9882 | -0.0210 | 0.990 | 0 | pass |  |
| lossless | strict | F_worst | 4.2109 | 4.0943 | -0.1166 | 0.972 | 0 | pass | +0.0522 |
| lossless | strict | P_full | 0.1669 | 0.1676 | +0.0008 | 1.005 | 0 | MISS |  |
| lossless | strict | P_worst | 0.2230 | 0.2252 | +0.0021 | 1.009 | 0 | MISS | +0.0209 |
| delivered | joint | F_full | 2.1467 | 2.1142 | -0.0325 | 0.985 | 0 | pass |  |
| delivered | joint | F_worst | 4.5225 | 4.4166 | -0.1059 | 0.977 | 0 | pass | +0.0599 |
| delivered | joint | P_full | 0.1100 | 0.1117 | +0.0017 | 1.016 | 0 | MISS |  |
| delivered | joint | P_worst | 0.1474 | 0.1483 | +0.0009 | 1.006 | 0 | MISS | +0.0187 |
| delivered | strict | F_full | 2.1467 | 2.1134 | -0.0333 | 0.985 | 0 | pass |  |
| delivered | strict | F_worst | 4.5383 | 4.4304 | -0.1079 | 0.976 | 0 | pass | +0.0598 |
| delivered | strict | P_full | 0.1097 | 0.1122 | +0.0025 | 1.022 | 0 | MISS |  |
| delivered | strict | P_worst | 0.1465 | 0.1498 | +0.0033 | 1.023 | 0 | MISS | +0.0207 |

## Identity and job bindings

| job | broker job | rc | AICLK and load at start | load at clip ends | AICLK at clip ends | `.ident` sha256 | `.libs` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ex4r | 250 | 0 | 32 x 800, load 6.91 | 11.50-16.60 | 1168-1350 (32 x 1350 on clips 4, 5) | 7e5f69d4...4699 | 387 files, 41df00d7...eba8 |
| ex2r | 258 | 0 | 32 x 800, load 10.53 | 14.03-16.30 | 1143-1350 (32 x 1350 on clips 2, 5) | 7e5f69d4...4699 | 387 files, 41df00d7...eba8 |
| ex5r | 261 | 0 | 32 x 800, load 6.47 | 12.78-15.63 | 1150-1350 (32 x 1350 on clip 5) | 7e5f69d4...4699 | 388 files, 2f5c5f9f...747c |

- `.ident`: equal in the three jobs. It holds 12 sha256 lines: drive1895.py 799b55cc..., job1895.sh 32f231e8...,
  r1895.sh 59eed18f..., cases1895.json d29d2ab5..., the six first / last pictures, the keys file
  `tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env` 6b68f60a..., and the tree's COMMIT file b7aa45f5.... It holds NO
  weights sha256.
- `.libs` (files mapped executable by the job's processes after the warm clip): ex4r and ex2r byte-equal. ex5r is
  NOT byte-equal: one extra line, `c488c4fb...8d64  /usr/bin/sleep`; its other 387 lines equal the other jobs'.
  Reported as it is, not fixed: whether this voids the two ex5 pairs is the reviewer's call.
- Keys: the logs do not print the H3_SOL keys by name. Shown by: the keys file above (same hash in each `.ident`; our
  copy with that hash holds H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2
  T1882_EDGE_LAST=2), the same five keys in each folder's `ARM-nvsched` mark, and every sidecar:
  `SolSchedule(tau=1.25, dense_steps=2, dense_layers=2, sinks=True, max_frames=None, pooled=True)`, edge_last 2.
  The log's `T1700 keys` line (fidelity keys all unset, arm served, build a29b7b89691c) is equal in the three jobs.
  The job summary line says `dense_steps=1`: stale text, the count behind it greps dense_steps=2, dense_layers=2.
- `T1882 edge ... ok=True`: 5 of 5 clips in each job (warm clip, two D, two A), 0 with ok=False. Arm clips: sparse
  forwards 4, blocks 0, 1, 45, 46 dense. Dense twins: sparse forwards 0.
- Sidecars (12 cohort clips): tree and overlay commit bd5ff4ccf50e, build a29b7b89691c, model flash, 6 forwards,
  request 243 frames 768x1344, frames 243 (lossless and delivered, counted by the rows tool), arm DDSSSS, twin
  DDDDDD, noise_error none. Lossless file sha256 = sidecar `frames_sha256` for all 12. Loaded model folder names
  equal in the three jobs (transformer `..._flash_fl2va_bf16_914cbb9c38f9`): a name, not a content hash.
- The warm clip (arm, seed 45) of each job has the same frames and audio sha256 as that job's arm clip of seed 45.
- These bindings do not prove that the loaded Python, config and weights were identical.

Start noise (sidecar `noise_sha256.video` / `.audio`), D and A:

| case | video D = A | audio D = A | video | audio | author rig (seed 45) |
| --- | --- | --- | --- | --- | --- |
| ex4-s45 | yes | yes | c7dde3354b3cd9e0... | 63a343c5686eec86... | equal, all 64 hex, video and audio |
| ex4-s46 | yes | yes | b37fc92522a06d38... | 691cca40dc54fb09... | no author hash given |
| ex2-s45 | yes | yes | c7dde3354b3cd9e0... | 63a343c5686eec86... | equal, all 64 hex, video and audio |
| ex2-s46 | yes | yes | b37fc92522a06d38... | 691cca40dc54fb09... | no author hash given |
| ex5-s45 | yes | yes | c7dde3354b3cd9e0... | 63a343c5686eec86... | equal, all 64 hex, video and audio |
| ex5-s46 | yes | yes | b37fc92522a06d38... | 691cca40dc54fb09... | no author hash given |

Delivered mp4 (fetched; local sha256 = box sha256 = the rows tool's `file_sha256`):

| clip | sha256 | lossless frames sha256 |
| --- | --- | --- |
| ex4-s45-D `t1895ex4-served-ex4s-n243-f6-e-s45-d5.mp4` | 239de94463c64740015790923df7d18bb3a7513c92964a40911e1ad3b5e258de | 647c7391c863170b... |
| ex4-s45-A `t1895ex4-served-ex4s-n243-f6-e-s45-d0.mp4` | 95daaedd727c7366a16cbce7fd1e0122038c37ccb317d5d3eb0e9a7dba96015c | a4765ecdf13d2de6... |
| ex4-s46-D `t1895ex4-served-ex4s-n243-f6-e-s46-d5.mp4` | 416939418b2e37787d5e75e3bb6c8d94bc913abbb93d9fb0fe204f580654d10b | 3b2a85d97b60c60c... |
| ex4-s46-A `t1895ex4-served-ex4s-n243-f6-e-s46-d0.mp4` | db83ed6ed6535fd4f7b9f91478ae6460e27c4d12a2d4c9ef6c730368bfca8244 | 002f9783c5b10352... |
| ex2-s45-D `t1895ex2-served-ex2s-n243-f6-e-s45-d5.mp4` | ecba77af24cb9239c53cdaf467a20551598669e25720248c312d3177afc7bcc3 | d8ecbd7cd76a73c5... |
| ex2-s45-A `t1895ex2-served-ex2s-n243-f6-e-s45-d0.mp4` | a1c3d81bc21d6b49c0e568e657013156985a939d2f8e68cbfd1d36d95e9a54f6 | ea3e36f6b7198922... |
| ex2-s46-D `t1895ex2-served-ex2s-n243-f6-e-s46-d5.mp4` | f6ad9687ce6ba8f4138792fb1359319db9e6012bb1bd6bb367cb9bebe69bfe45 | e9485e2b370bcf96... |
| ex2-s46-A `t1895ex2-served-ex2s-n243-f6-e-s46-d0.mp4` | c3b59287a3dd3e2125b264824a5ac9a6fcf02f17e05b4e0510bd22aa36113913 | 4544cbf09fabbac8... |
| ex5-s45-D `t1895ex5-served-ex5s-n243-f6-e-s45-d5.mp4` | 86d2b8117d0023264a7840c96c2a3cfad42840ece0e3ed759b3f6a9321852501 | 422c1b85a384126f... |
| ex5-s45-A `t1895ex5-served-ex5s-n243-f6-e-s45-d0.mp4` | 657f93de4aa22532675747e959fea66100e8856a26095e43f3e19e1183e71c0c | b6e99e6ad51cd591... |
| ex5-s46-D `t1895ex5-served-ex5s-n243-f6-e-s46-d5.mp4` | 5755e36a138a898e25a35d2a8b361a18e14a42e4e521fc49fef7eb4a332c15d0 | 9348951fe7af1302... |
| ex5-s46-A `t1895ex5-served-ex5s-n243-f6-e-s46-d0.mp4` | 618db05ee55cda7a61e6c894ef59f6603a7457880c3dc1e9feffbe10a648756f | 97147c23c9dc2639... |

## Background stability (diagnostic, no pass line)

`tt-project/t990/bgstab.py --pairs` on the fetched delivered mp4s (default reading: grey from the mp4), 10:00-10:02 PST
on blx04 through fasth3-cpu. swim = px a frame of background motion that is not the camera's.

| case | dense swim_mean | arm swim_mean | ratio_own | ratio_mean | static_frac D / A | mask_iou | camera px D / A | stride |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ex4-s45 | 0.1006 | 0.0990 | 0.794 | 0.984 | 0.754 / 0.719 | 0.949 | 0.004 / 0.005 | 12 |
| ex4-s46 | 0.0723 | 0.0782 | 1.003 | 1.082 | 0.731 / 0.715 | 0.963 | 0.004 / 0.004 | 12 |
| ex2-s45 | 0.7761 | 0.7624 | 0.979 | 0.982 | 0.341 / 0.309 | 0.869 | 1.351 / 1.349 | 12 |
| ex2-s46 | 0.5411 | 0.5483 | 0.942 | 1.013 | 0.469 / 0.451 | 0.854 | 2.620 / 2.614 | 12 |
| ex5-s45 | 0.2345 | 0.2440 | 0.968 | 1.041 | 0.383 / 0.368 | 0.944 | 1.090 / 1.100 | 12 |
| ex5-s46 | 0.2317 | 0.2337 | 1.019 | 1.009 | 0.509 / 0.517 | 0.961 | 1.004 / 0.991 | 12 |

The sheet counts a pair only when both cameras move 0.5 px a frame or more: the two ex4 pairs (still camera, 0.004
px) are outside that rule, their figures are given as read. Rows: `$A/diag/bg.jsonl`, pictures `$A/diag/bgviz/`.

## Console (diagnostic only; rule of message 5815)

`tt-project/t1883/flickfair1883.py`, still-area flicker in grey levels of 255, frames 24-242, 16x16 blocks, a set =
the 20 % of blocks that move least (754 blocks). Equal named encode: our raw frames (D and A of ex4) re-encoded at
libx264 defaults crf 23 (`tt-project/t1792/enc1792.py --mode crf23`, driver `tt-project/t1895/console1895.sh`, ended
11:06 PST rc 0); Console's clips as delivered (its own crf 23 export). Console LightX2V clips exist only for ex4
(first + last, seeds 42, 43, 44: other content, other seeds, so only own-blocks figures compare):
`/home/smarton/fasth3/data/console-lines/clips/ttc-lx-ex4s-e-s4{2,3,4}/`. Task 1883's own record is scene st1 only.

| case | still in both: dense / arm (ratio) | strict both [blocks] | own stillest: dense / arm (ratio) | Console own (s42 / s43 / s44) | arm at or under Console |
| --- | --- | --- | --- | --- | --- |
| ex4-s45 | 0.034 / 0.040 (1.16) | 0.030 / 0.038 (1.29) [496] | 0.028 / 0.038 (1.33) | 0.095 / 0.099 / 0.101 | yes |
| ex4-s46 | 0.036 / 0.043 (1.20) | 0.030 / 0.040 (1.32) [484] | 0.031 / 0.040 (1.32) | 0.095 / 0.099 / 0.101 | yes |
| ex2-s45 | | | | no Console figure for this case | |
| ex2-s46 | | | | no Console figure for this case | |
| ex5-s45 | | | | no Console figure for this case | |
| ex5-s46 | | | | no Console figure for this case | |

No clip was rendered for this; four re-encodes only: `$A/diag/crf23/*-crf23.mp4` (sha256 in `$A/diag/crf23/sha256.txt`).
Outputs: `$A/diag/console-ex4-s45-crf23.txt|.json`, `-s46-crf23`. The earlier read on unequal encodes (our ultrafast
crf 20 export against Console's crf 23: arm own 0.060 / 0.062, dense 0.049 / 0.051; `$A/diag/console-ex4-s45.txt`,
`-s46`) is kept on disk and was not sent as a figure to ltx-rt-mac.

## Still missing (other steps or owners)

Author fp32 rows: the author renders run (none finished); the author tool is pinned (`acc1895author.py`, sha256
f4ee56fa...9c60, `AUTHOR-TOOL-PIN.json`, sent 11:01 PST as reply 9dc831e9ef25d4ee); its calibration on D-R bytes and
the addendum RULE-v2-author are owed before any A-R figure. VBench (list filed, no scoring started by task 1895),
playback / listening.

## Files

- `A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance`: `rows-v2/<case>.json|.txt` and `rows-v2/rows-v2.log`,
  `rows/<case>.json` and `rows/rows.log` (first rule), `clips/`, `jobs/`, `box-sha256.txt`, `diag/`,
  `scorer/LIST-a-fl-cohort.txt` (15 lines; LIST note filed 10:01:23 PST).
- Box: `/mnt/raid/smarton/fasth3-d30u08/t1895/rows-v2/`, `rows/`; lossless frames stay there.
- Notes as sent: `tt-project/t1895/draft-rows-flicker.txt` (line 1 = the rows note, sent 10:53 PST as reply
  1a1f3782df0c7d65; line 3 = bindings and diagnostics, sent 11:06 PST as reply 9409896c944604aa);
  `tt-project/t1895/draft-author-pin.txt` (author tool pin, reply 9dc831e9ef25d4ee).
