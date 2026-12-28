# Full-trajectory tests of expert precision and attention history

Each experiment consumes the same prompt IDs and uses the original masks and FP32 teacher outputs at all ten windows. The last window has 1,048,192 prior tokens and 384 forced tokens. Each study traverses the full million tokens once, saving a recurrent state at the last whole 1,024-token block before each window. The adapter computes the last prompt logit and 384 subsequent logits. After the window, the following request restores that block and overwrites the tail using prompt arithmetic. Each restore checks the hit count.

The original control reproduced **all 504,627,200 logits** of the [independent full runs](6b99aafd2d2-windows.md) exactly. For each alternative expert allocation, the outputs from two independent restores, at the bulk boundary and at 128 tokens before the prompt ends, agreed on that same number of logits. These two alternatives only use the teacher to score predictions. Neither changes the decode matrices. Both increase the bulk expert weight budget by two BF16 planes or 670,924,800 bytes per chip. Their 1.342 s read floor replaces a 0.671 s read for the corresponding single operand at full occupancy across 1,024 chunks, a net increase of 0.671 s at 512 GB/s. In both diagnostics all five early expert layers use paired up projections. Add 10 keeps paired down projections at layers 1, 3, 6 and 8. Shift 8 moves the layer 8 down pair to 10.

Every other change here supplies earlier FP32 KV in the physical two-plane format at specific boundaries. Early all replaces layer 5, 12, 19, 26, 33 and 42 history once at 32K. Half does this once after 524,288 tokens. Periodic rewrites the full earlier history at each listed boundary. A layer filter changes only those layers. The interventions leave all recurrent histories as computed on QB2. The first score affected is the window *after* a correction. Every unmodified prefix is checked against the cold control. These substitutions use information unavailable during inference. They only isolate the source of the drift.

## Interpretation

Both actual expert allocations increased the largest p95, to .18238 and .14427 versus .11835. They also regressed at the endpoint. Both were rejected. The early KV controls had a different effect. The change in endpoint p95 from replacing layer 12 alone was −.02514. Replacing the other five alone changed it by +.00391. The same comparisons at 786,432 give −.07115 and +.05393. The effects do not add. Correcting all six produced .04047 there, still over twice the .020 ceiling. Even periodic replacement allowed error to grow again between boundaries. These observations are consistent with [sensitivity to both families of persistent state](6b99aafd2d2-history.md) in the independent suffix tests.

## Experiments

| Run | UTC start | Commit | Seconds | Hours | Module arguments |
|---|---|---|---:|---:|---|
| Original | 20261228-094311 | b286d6e5698 | 1189.25 | 0.3303 | — |
| Add 10 | 20261228-104326 | adedce72dbc | 1252.27 | 0.3479 | `add10` |
| Shift 8 | 20261228-114734 | cc84f52fd53 | 1347.30 | 0.3743 | `shift8` |
| Early all | 20261228-101840 | 855a5caa1a9 | 1219.25 | 0.3387 | `--fix-at 32768` |
| Early 12 | 20261228-123935 | 816408b6f71 | 1202.23 | 0.3340 | `--fix-at 32768 --layers 12` |
| Early others | 20261228-125937 | f569507d9c1 | 1162.18 | 0.3228 | `--fix-at 32768 --layers 5 19 26 33 42` |
| Half | 20261228-110418 | a70e40a46cf | 1255.30 | 0.3487 | `--fix-at 524288` |
| Periodic | 20261228-112514 | 8382fb99926 | 1339.28 | 0.3720 | `--fix-at 32768 131072 262144 393216 524288 655360 786432 917504` |

## Results

KL is in nats, FP32 relative to QB2. The last two columns apply the unmodified checks for the long and maximum fixtures, respectively, to each diagnostic row. Each includes the check on every bucket. These comparisons leave the original acceptance results unchanged.

| Run | Prior tokens | Top-1 count | Top-1 % | Mean KL | p95 KL | Worst bucket p95 | 32K bounds | 1M bounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 32768 | 355/358 | 99.162 | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| Original | 65536 | 348/349 | 99.713 | 0.0002716 | 0.0006512 | 0.0015700 | Met | Met |
| Original | 131072 | 366/367 | 99.728 | 0.0003658 | 0.0005638 | 0.0007952 | Met | Met |
| Original | 262144 | 364/368 | 98.913 | 0.0022031 | 0.0019678 | 0.0026438 | Met | Met |
| Original | 393216 | 348/351 | 99.145 | 0.0066009 | 0.0083851 | 0.0278965 | Missed | Met |
| Original | 524288 | 343/351 | 97.721 | 0.0070235 | 0.0153460 | 0.0423450 | Missed | Met |
| Original | 655360 | 340/356 | 95.506 | 0.0197554 | 0.0871122 | 0.1059618 | Missed | Missed |
| Original | 786432 | 332/354 | 93.785 | 0.0224261 | 0.1183527 | 0.1505196 | Missed | Missed |
| Original | 917504 | 333/349 | 95.415 | 0.0225425 | 0.1077570 | 0.1181728 | Missed | Missed |
| Original | 1048192 | 343/351 | 97.721 | 0.0076610 | 0.0406445 | 0.0432017 | Missed | Missed |
| Add 10 | 32768 | 355/358 | 99.162 | 0.0009197 | 0.0001490 | 0.0001859 | Met | Met |
| Add 10 | 65536 | 348/349 | 99.713 | 0.0004508 | 0.0008194 | 0.0013814 | Met | Met |
| Add 10 | 131072 | 366/367 | 99.728 | 0.0004001 | 0.0005003 | 0.0012382 | Met | Met |
| Add 10 | 262144 | 365/368 | 99.185 | 0.0018534 | 0.0020155 | 0.0021592 | Missed | Met |
| Add 10 | 393216 | 347/351 | 98.860 | 0.0049906 | 0.0130530 | 0.0649248 | Missed | Met |
| Add 10 | 524288 | 345/351 | 98.291 | 0.0078444 | 0.0248198 | 0.0366564 | Missed | Missed |
| Add 10 | 655360 | 340/356 | 95.506 | 0.0246573 | 0.1180191 | 0.1620775 | Missed | Missed |
| Add 10 | 786432 | 329/354 | 92.938 | 0.0412409 | 0.1823768 | 0.2231065 | Missed | Missed |
| Add 10 | 917504 | 332/349 | 95.129 | 0.0249678 | 0.1035132 | 0.1136344 | Missed | Missed |
| Add 10 | 1048192 | 339/351 | 96.581 | 0.0116039 | 0.0468267 | 0.0714241 | Missed | Missed |
| Shift 8 | 32768 | 355/358 | 99.162 | 0.0006619 | 0.0001186 | 0.0002541 | Met | Met |
| Shift 8 | 65536 | 346/349 | 99.140 | 0.0002438 | 0.0005032 | 0.0018116 | Met | Met |
| Shift 8 | 131072 | 365/367 | 99.455 | 0.0002437 | 0.0008673 | 0.0011565 | Met | Met |
| Shift 8 | 262144 | 364/368 | 98.913 | 0.0022454 | 0.0032074 | 0.0064159 | Missed | Met |
| Shift 8 | 393216 | 347/351 | 98.860 | 0.0058309 | 0.0105985 | 0.0508270 | Missed | Met |
| Shift 8 | 524288 | 342/351 | 97.436 | 0.0076847 | 0.0191878 | 0.0451588 | Missed | Met |
| Shift 8 | 655360 | 343/356 | 96.348 | 0.0190996 | 0.0754978 | 0.0877709 | Missed | Missed |
| Shift 8 | 786432 | 333/354 | 94.068 | 0.0285743 | 0.1442696 | 0.2088307 | Missed | Missed |
| Shift 8 | 917504 | 334/349 | 95.702 | 0.0242252 | 0.1117937 | 0.1227497 | Missed | Missed |
| Shift 8 | 1048192 | 340/351 | 96.866 | 0.0087166 | 0.0467636 | 0.0497270 | Missed | Missed |
| Early all | 32768 | 355/358 | 99.162 | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| Early all | 65536 | 348/349 | 99.713 | 0.0002503 | 0.0005407 | 0.0017559 | Met | Met |
| Early all | 131072 | 365/367 | 99.455 | 0.0003056 | 0.0001860 | 0.0002251 | Met | Met |
| Early all | 262144 | 366/368 | 99.457 | 0.0020467 | 0.0022644 | 0.0026385 | Missed | Met |
| Early all | 393216 | 350/351 | 99.715 | 0.0052101 | 0.0075003 | 0.0248940 | Missed | Met |
| Early all | 524288 | 348/351 | 99.145 | 0.0055849 | 0.0155041 | 0.0172200 | Missed | Met |
| Early all | 655360 | 347/356 | 97.472 | 0.0195796 | 0.0894666 | 0.0869376 | Missed | Missed |
| Early all | 786432 | 340/354 | 96.045 | 0.0174351 | 0.0404672 | 0.0722043 | Missed | Missed |
| Early all | 917504 | 337/349 | 96.562 | 0.0113673 | 0.0526534 | 0.0824461 | Missed | Missed |
| Early all | 1048192 | 343/351 | 97.721 | 0.0048454 | 0.0177748 | 0.0266085 | Missed | Met |
| Early 12 | 32768 | 355/358 | 99.162 | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| Early 12 | 65536 | 347/349 | 99.427 | 0.0001757 | 0.0002369 | 0.0011060 | Met | Met |
| Early 12 | 131072 | 365/367 | 99.455 | 0.0002445 | 0.0003505 | 0.0004671 | Met | Met |
| Early 12 | 262144 | 366/368 | 99.457 | 0.0027186 | 0.0023429 | 0.0072093 | Missed | Met |
| Early 12 | 393216 | 350/351 | 99.715 | 0.0057166 | 0.0079200 | 0.0111455 | Missed | Met |
| Early 12 | 524288 | 344/351 | 98.006 | 0.0058069 | 0.0178871 | 0.0190954 | Missed | Met |
| Early 12 | 655360 | 346/356 | 97.191 | 0.0147689 | 0.0886671 | 0.1497119 | Missed | Missed |
| Early 12 | 786432 | 340/354 | 96.045 | 0.0119021 | 0.0472045 | 0.0980250 | Missed | Missed |
| Early 12 | 917504 | 338/349 | 96.848 | 0.0185034 | 0.0736825 | 0.1286276 | Missed | Missed |
| Early 12 | 1048192 | 344/351 | 98.006 | 0.0044877 | 0.0154998 | 0.0219712 | Missed | Met |
| Early others | 32768 | 355/358 | 99.162 | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| Early others | 65536 | 346/349 | 99.140 | 0.0038260 | 0.0004651 | 0.0020658 | Met | Met |
| Early others | 131072 | 365/367 | 99.455 | 0.0004207 | 0.0004021 | 0.0005757 | Met | Met |
| Early others | 262144 | 364/368 | 98.913 | 0.0020138 | 0.0029507 | 0.0094032 | Missed | Met |
| Early others | 393216 | 348/351 | 99.145 | 0.0029814 | 0.0052806 | 0.0139781 | Missed | Met |
| Early others | 524288 | 344/351 | 98.006 | 0.0070821 | 0.0152620 | 0.0344176 | Missed | Met |
| Early others | 655360 | 338/356 | 94.944 | 0.0226031 | 0.0973975 | 0.1011280 | Missed | Missed |
| Early others | 786432 | 332/354 | 93.785 | 0.0309724 | 0.1722794 | 0.1983429 | Missed | Missed |
| Early others | 917504 | 330/349 | 94.556 | 0.0236901 | 0.1164929 | 0.1289814 | Missed | Missed |
| Early others | 1048192 | 340/351 | 96.866 | 0.0088169 | 0.0445585 | 0.0496808 | Missed | Missed |
| Half | 32768 | 355/358 | 99.162 | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| Half | 65536 | 348/349 | 99.713 | 0.0002716 | 0.0006512 | 0.0015700 | Met | Met |
| Half | 131072 | 366/367 | 99.728 | 0.0003658 | 0.0005638 | 0.0007952 | Met | Met |
| Half | 262144 | 364/368 | 98.913 | 0.0022031 | 0.0019678 | 0.0026438 | Met | Met |
| Half | 393216 | 348/351 | 99.145 | 0.0066009 | 0.0083851 | 0.0278965 | Missed | Met |
| Half | 524288 | 343/351 | 97.721 | 0.0070235 | 0.0153460 | 0.0423450 | Missed | Met |
| Half | 655360 | 347/356 | 97.472 | 0.0108016 | 0.0602821 | 0.0839264 | Missed | Missed |
| Half | 786432 | 341/354 | 96.328 | 0.0108924 | 0.0408984 | 0.0876717 | Missed | Missed |
| Half | 917504 | 342/349 | 97.994 | 0.0093525 | 0.0522586 | 0.0682668 | Missed | Missed |
| Half | 1048192 | 342/351 | 97.436 | 0.0037710 | 0.0174648 | 0.0310543 | Missed | Met |
| Periodic | 32768 | 355/358 | 99.162 | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| Periodic | 65536 | 348/349 | 99.713 | 0.0002503 | 0.0005407 | 0.0017559 | Met | Met |
| Periodic | 131072 | 365/367 | 99.455 | 0.0003056 | 0.0001860 | 0.0002251 | Met | Met |
| Periodic | 262144 | 366/368 | 99.457 | 0.0020029 | 0.0021044 | 0.0025029 | Missed | Met |
| Periodic | 393216 | 350/351 | 99.715 | 0.0025317 | 0.0082084 | 0.0221151 | Missed | Met |
| Periodic | 524288 | 346/351 | 98.575 | 0.0045609 | 0.0163929 | 0.0171140 | Missed | Met |
| Periodic | 655360 | 349/356 | 98.034 | 0.0114804 | 0.0555235 | 0.0690090 | Missed | Missed |
| Periodic | 786432 | 340/354 | 96.045 | 0.0167847 | 0.0400719 | 0.1142227 | Missed | Missed |
| Periodic | 917504 | 343/349 | 98.281 | 0.0070594 | 0.0360449 | 0.0736144 | Missed | Missed |
| Periodic | 1048192 | 344/351 | 98.006 | 0.0059096 | 0.0215493 | 0.0366371 | Missed | Missed |

## Reproduction

In the model directory, use the original checkpoint W, teacher directory D, verified histories P, shipping suffix capture Y, cold intermediate snapshot A and maximum snapshot Z. The recorded captures were 20261228-051939, 20261228-081914 and 20261227-124633 respectively, all on 6b99aafd2d2. Use the commit and flags in the table with the matching command, on a free mesh. Pass no flags for the original control. For a separate isolated test of either expert layout from the exact post-5 activation, append `--probe` to the expert test.

```bash
export HF_HUB_OFFLINE=1 TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1
R=models.autoports.nemotron_cascade.reference
python job.py --rev "$rev" --timeout 4000 --idle 440 -- python -u -m "$R.max_progressive" "$W" "$D" "$P" "$D/windows60" "$A/adapter" "$Z/adapter" "${flags[@]}"
python job.py --rev "$rev" --timeout 4050 --idle 440 -- python -u -m "$R.max_pair_budget" "$W" "$D" "$P" "$Y" "$D/windows60" "$variant"
```
