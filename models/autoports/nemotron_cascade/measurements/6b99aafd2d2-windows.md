# Intermediate position checks on 6b99aafd2d2

Each row begins at the last prompt logit, then feeds the same 384 consecutive teacher inputs. All windows use a single 1,048,576-token trajectory, the original masks, a 1,024-token prompt chunk size and all eligible positions. None of these lengths were selected by their errors. The independent endpoint is the original shipping measurement. The preceding nine use device snapshot 20261228-081914-6b99aafd2d2. Cold and restored logits had maximum absolute difference zero for each of the ten windows, 504,627,200 values in total.

For comparison the original long bound requires top-1 at least 97.5%, mean KL at most .004 and p95 at most .002. At maximum length the corresponding bounds are 96%, .016 and .020. Both require every bucket's p95 at most .085. KL is in nats, FP32 relative to adapter. The new rows are diagnostic. These are different pieces of text, so changes across rows include the effect of content. No interpolation or change to a limit follows from this table.

| Prior tokens | Matches | Top-1 | Mean KL | p95 KL | Worst bucket p95 | 32K bounds | 1M bounds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 355/358 | 99.162% | 0.0009787 | 0.0001492 | 0.0002477 | Met | Met |
| 65536 | 348/349 | 99.713% | 0.0002716 | 0.0006512 | 0.0015700 | Met | Met |
| 131072 | 366/367 | 99.728% | 0.0003658 | 0.0005638 | 0.0007952 | Met | Met |
| 262144 | 364/368 | 98.913% | 0.0022031 | 0.0019678 | 0.0026438 | Met | Met |
| 393216 | 348/351 | 99.145% | 0.0066009 | 0.0083851 | 0.0278965 | Missed | Met |
| 524288 | 343/351 | 97.721% | 0.0070235 | 0.0153460 | 0.0423450 | Missed | Met |
| 655360 | 340/356 | 95.506% | 0.0197554 | 0.0871122 | 0.1059618 | Missed | Missed |
| 786432 | 332/354 | 93.785% | 0.0224261 | 0.1183527 | 0.1505196 | Missed | Missed |
| 917504 | 333/349 | 95.415% | 0.0225425 | 0.1077570 | 0.1181728 | Missed | Missed |
| 1048192 | 343/351 | 97.721% | 0.0076610 | 0.0406445 | 0.0432017 | Missed | Missed |

| Prior tokens | Scored interval | Count | Top-1 | Mean KL | p95 KL |
|---:|---|---:|---:|---:|---:|
| 32768 | 32767–32894 | 128 | 98.438% | 0.0016072 | 0.0001371 |
| 32768 | 32895–33022 | 112 | 100.000% | 0.0000820 | 0.0000015 |
| 32768 | 33023–33140 | 118 | 99.153% | 0.0011481 | 0.0002477 |
| 65536 | 65535–65662 | 110 | 100.000% | 0.0003289 | 0.0015700 |
| 65536 | 65663–65790 | 128 | 99.219% | 0.0001985 | 0.0000658 |
| 65536 | 65791–65918 | 110 | 100.000% | 0.0003019 | 0.0009008 |
| 65536 | 65919–65919 | 1 | 100.000% | 0.0000006 | 0.0000006 |
| 131072 | 131071–131198 | 128 | 99.219% | 0.0000835 | 0.0002758 |
| 131072 | 131199–131326 | 110 | 100.000% | 0.0007452 | 0.0004685 |
| 131072 | 131327–131454 | 128 | 100.000% | 0.0003249 | 0.0007952 |
| 131072 | 131455–131455 | 1 | 100.000% | 0.0000000 | 0.0000000 |
| 262144 | 262143–262270 | 128 | 100.000% | 0.0028767 | 0.0026438 |
| 262144 | 262271–262398 | 111 | 97.297% | 0.0024245 | 0.0012531 |
| 262144 | 262399–262526 | 128 | 99.219% | 0.0013528 | 0.0013616 |
| 262144 | 262527–262527 | 1 | 100.000% | 0.0002538 | 0.0002538 |
| 393216 | 393215–393342 | 112 | 99.107% | 0.0128715 | 0.0278965 |
| 393216 | 393343–393470 | 128 | 99.219% | 0.0027928 | 0.0048899 |
| 393216 | 393471–393598 | 110 | 99.091% | 0.0047075 | 0.0085943 |
| 393216 | 393599–393599 | 1 | 100.000% | 0.0000097 | 0.0000097 |
| 524288 | 524287–524414 | 110 | 99.091% | 0.0067611 | 0.0191448 |
| 524288 | 524415–524542 | 128 | 96.094% | 0.0025255 | 0.0052472 |
| 524288 | 524543–524670 | 112 | 98.214% | 0.0124802 | 0.0423450 |
| 524288 | 524671–524671 | 1 | 100.000% | 0.0004975 | 0.0004975 |
| 655360 | 655359–655481 | 123 | 95.935% | 0.0109164 | 0.0615829 |
| 655360 | 655498–655614 | 117 | 95.726% | 0.0270521 | 0.0652340 |
| 655360 | 655615–655730 | 116 | 94.828% | 0.0217682 | 0.1059618 |
| 786432 | 786431–786558 | 113 | 92.035% | 0.0318473 | 0.1505196 |
| 786432 | 786559–786681 | 123 | 94.309% | 0.0227135 | 0.1179732 |
| 786432 | 786698–786814 | 117 | 95.726% | 0.0126742 | 0.0532590 |
| 786432 | 786815–786815 | 1 | 0.000% | 0.0634581 | 0.0634581 |
| 917504 | 917503–917630 | 110 | 94.545% | 0.0192512 | 0.1181728 |
| 917504 | 917631–917758 | 128 | 98.438% | 0.0226043 | 0.0776255 |
| 917504 | 917759–917886 | 110 | 92.727% | 0.0259639 | 0.1139146 |
| 917504 | 917887–917887 | 1 | 100.000% | 0.0003254 | 0.0003254 |
| 1048192 | 1048191–1048318 | 112 | 99.107% | 0.0093067 | 0.0382206 |
| 1048192 | 1048319–1048446 | 128 | 96.094% | 0.0082163 | 0.0432017 |
| 1048192 | 1048447–1048574 | 110 | 98.182% | 0.0053821 | 0.0339763 |
| 1048192 | 1048575–1048575 | 1 | 100.000% | 0.0029609 | 0.0029609 |

## Reproduction

Run from the checkout root in the activated environment. D holds the original max.pt, resume.pt with the post-42 residual and the independent long.pt. W is the original checkpoint. X is a new output directory. Use the current diagnostic code, first committed at 405471e8a88, to regenerate the teacher. Pass a new empty directory via `--boundaries` to also check and record the last four recurrent states. The reference requires the recovered final window to match the full original teacher exactly before writing any windows.

```bash
M=models/autoports/nemotron_cascade
R=models.autoports.nemotron_cascade.reference
python -m "$R.max_windows" "$D" "$X" --weights "$W" --threads 8
TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1 python "$M/job.py" --rev 6b99aafd2d2 --timeout 6400 --idle 420 -- python -u -m "$R.compare" --cached --chunk 1024 --logits-dir adapter "$X"/p{32768,65536,131072,262144,393216,524288,655360,786432,917504}.pt
```

Use the absolute path to X. Set A to the resulting snapshot and Z to the full 1M qualification snapshot. The table generator also checks bit equality of cold and restored logits.

```bash
python -m "$R.max_windows" "$D" "$X" --saved "$A/adapter" --maximum "$Z/adapter" --threads 3
```
