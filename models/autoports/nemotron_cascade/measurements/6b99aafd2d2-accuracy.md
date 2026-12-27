# Per-layer and adapter measurements on 6b99aafd2d2

The 20261227-123625 snapshot used the original BF16 checkpoint with float32 CPU operations. The first three rows below are scored against preset bounds. The last two compare the final SWE turn after two types of history. Each uses 488 response tokens. The batch test compared every active logit at solo, padded, full and mixed widths.

| Input | Matches | Top-1 | KL mean | KL p95 | Bounds |
|---|---:|---:|---:|---:|---:|
| short | 127/128 | 99.219% | 0.0005352 | 0.0027939 | Met |
| agent | 476/479 | 99.374% | 0.0046723 | 0.0024787 | Met |
| long | 355/358 | 99.162% | 0.0007338 | 0.0001407 | Met |
| swe-turn | 488/488 | 100.000% | 0.0007793 | 0.0026523 | Diagnostic |
| swe-full | 485/488 | 99.385% | 0.0000773 | 0.0003984 | Diagnostic |

| Input | Positions | Scored | Top-1 | KL mean | KL p95 |
|---|---:|---:|---:|---:|---:|
| short | 0–127 | 128 | 99.219% | 0.0005352 | 0.0027939 |
| agent | 511–638 | 110 | 99.091% | 0.0071802 | 0.0258712 |
| agent | 639–766 | 128 | 100.000% | 0.0004344 | 0.0001660 |
| agent | 767–894 | 112 | 98.214% | 0.0119142 | 0.0183012 |
| agent | 895–1022 | 128 | 100.000% | 0.0004548 | 0.0000909 |
| agent | 1023–1023 | 1 | 100.000% | 0.0000118 | 0.0000118 |
| long | 32767–32894 | 128 | 98.438% | 0.0008371 | 0.0001203 |
| long | 32895–33022 | 112 | 100.000% | 0.0000781 | 0.0000011 |
| long | 33023–33140 | 118 | 99.153% | 0.0012441 | 0.0001994 |
| swe-turn | 2010–2137 | 128 | 100.000% | 0.0014499 | 0.0053098 |
| swe-turn | 2138–2265 | 128 | 100.000% | 0.0008954 | 0.0029767 |
| swe-turn | 2266–2393 | 128 | 100.000% | 0.0004924 | 0.0019323 |
| swe-turn | 2394–2497 | 104 | 100.000% | 0.0001640 | 0.0006328 |
| swe-full | 12692–12819 | 128 | 99.219% | 0.0000943 | 0.0003905 |
| swe-full | 12820–12947 | 128 | 100.000% | 0.0000662 | 0.0003871 |
| swe-full | 12948–13075 | 128 | 100.000% | 0.0000801 | 0.0004401 |
| swe-full | 13076–13179 | 104 | 98.077% | 0.0000666 | 0.0003827 |

## Isolated per-layer inputs

Prompt and decode use 128 teacher tokens from the short fixture. The other pages use the agent fixture. Each row summarizes the indicated family across its full set of layer indices.

| Pass | Family | Layers | Residual PCC min | Residual rel. L2 max | Branch PCC min | Branch rel. L2 max | Worst branch layer | Branch gain there |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt | MAMBA | 23 | 0.9999992 | 0.0000909 | 0.9999994 | 0.0003135 | 21 | 1.0000173 |
| prompt | MOE | 23 | 0.9999948 | 0.0033201 | 0.9999616 | 0.0087511 | 15 | 0.9998742 |
| prompt | ATTENTION | 6 | 0.9999996 | 0.0000713 | 0.9999997 | 0.0002368 | 5 | 0.9999975 |
| decode | MAMBA | 23 | 0.9999990 | 0.0000898 | 0.9999990 | 0.0003046 | 21 | 1.0000163 |
| decode | MOE | 23 | 0.9999948 | 0.0033201 | 0.9999616 | 0.0087511 | 15 | 0.9998742 |
| decode | ATTENTION | 6 | 0.9999993 | 0.0001919 | 0.9999991 | 0.0003873 | 19 | 1.0000029 |
| page256 | MAMBA | 23 | 0.9999996 | 0.0000294 | 0.9999995 | 0.0000904 | 28 | 1.0000004 |
| page256 | MOE | 23 | 0.9999769 | 0.0068436 | 0.9998596 | 0.0166937 | 34 | 0.9996478 |
| page256 | ATTENTION | 6 | 0.9999991 | 0.0000966 | 0.9999996 | 0.0002179 | 42 | 1.0000088 |
| page512 | MAMBA | 23 | 0.9999996 | 0.0000296 | 0.9999990 | 0.0000888 | 28 | 1.0000007 |
| page512 | MOE | 23 | 0.9999889 | 0.0048351 | 0.9999265 | 0.0121272 | 34 | 0.9998174 |
| page512 | ATTENTION | 6 | 0.9999996 | 0.0001021 | 0.9999991 | 0.0002068 | 12 | 0.9999926 |
| page1024 | MAMBA | 23 | 0.9999994 | 0.0000302 | 0.9999994 | 0.0000889 | 28 | 1.0000006 |
| page1024 | MOE | 23 | 0.9999932 | 0.0036855 | 0.9999564 | 0.0094481 | 34 | 0.9999078 |
| page1024 | ATTENTION | 6 | 0.9999996 | 0.0001023 | 0.9999994 | 0.0002064 | 12 | 0.9999930 |

## Shared page and preemption tests

Snapshot 20261227-124306. Every entry reports the counts of different logits by user for the initial position followed by two more steps. There are 131072 vocabulary columns per user per step.

~~~text
Shared prompt packed B2 vs solo diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (129, 161, 128, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (129, 256, 128, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (129, 1024, 128, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (417, 417, 384, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (1024, 1024, 896, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt older second KV page diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt initial chunk before any snapshot diffs by step and user [[0], [0], [0]] max 0.0
Shared prompt preempted 128 + one generated token diffs by step and user [[0], [0], [0]] max 0.0
Shared prompt (385, 385, 384, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (386, 386, 384, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (415, 415, 384, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (416, 416, 384, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
Shared prompt (641, 641, 640, 'normal', 'direct KV') diffs by step and user [[0, 0], [0, 0], [0, 0]] max 0.0
~~~

## Maximum context

The final cold prompt and restored replay in 20261227-124633 used the shipping adapter, 1,024-token chunks, full 1,048,576-position fixture, 384 teacher steps and the frozen 351-position scoring mask. The saved snapshot restored 1,048,064 tokens. Both runs reproduced all 50,462,720 vocabulary entries of the selected trial, 20261227-121349 with the early recurrent and all attention outputs paired. The wrapper returned 1 on the p95 bound.

| Input | Matches | Top-1 | KL mean | KL p95 | Bounds |
|---|---:|---:|---:|---:|---:|
| max | 343/351 | 97.721% | 0.0076610 | 0.0406445 | Missed |

| Input | Positions | Scored | Top-1 | KL mean | KL p95 |
|---|---:|---:|---:|---:|---:|
| max | 1048191–1048318 | 112 | 99.107% | 0.0093067 | 0.0382206 |
| max | 1048319–1048446 | 128 | 96.094% | 0.0082163 | 0.0432017 |
| max | 1048447–1048574 | 110 | 98.182% | 0.0053821 | 0.0339763 |
| max | 1048575–1048575 | 1 | 100.000% | 0.0029609 | 0.0029609 |
