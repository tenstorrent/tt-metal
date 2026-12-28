# What the million-token history contributes

Conditional QB2 experiment at 971beb7fbe6. The serving programs and weights are unchanged from 6b99aafd2d2. Snapshot 20261228-100800, 639.14 s. All 32 cases use the same final 1,024 inputs and configuration, scoring the 351 originally selected logit rows. The normal control restores the shipped state and KV from the separate 20261228-051939 capture. KV inputs use two BF16 planes per tensor. True K and V are encoded into those planes before the device replay. The recurrent state and convolution history are FP32. The CPU histories are diagnostic inputs unavailable in normal inference.

The three state ranges replace only the recurrent states and convolution histories in that inclusive range. The all-states case replaces all 23 pairs, keeping device KV. All-history also replaces every earlier K and V. Every all-except-state row starts from all-history with just that one layer's recurrence and convolution history taken from the device. All-kv replaces all K and V, keeping all original device recurrent histories. Each report counts logits equal to the normal shipped control over the entire 385 by 131072 matrix. The first and final controls had to match that matrix exactly.

| Condition | Matches | Top-1 | Mean KL | p95 KL | Worst bucket p95 | Unchanged logits |
|---|---:|---:|---:|---:|---:|---:|
| control | 343/351 | 97.721% | 0.0076610 | 0.0406445 | 0.0432017 | 50462720 |
| states-0-18 | 335/351 | 95.442% | 0.0112924 | 0.0609308 | 0.0789707 | 30629252 |
| states-19-41 | 337/351 | 96.011% | 0.0092170 | 0.0483792 | 0.0592425 | 32833236 |
| states-42-51 | 341/351 | 97.151% | 0.0078138 | 0.0437848 | 0.0452464 | 43723458 |
| all-states | 340/351 | 96.866% | 0.0107128 | 0.0494635 | 0.0532976 | 28326713 |
| all-history | 346/351 | 98.575% | 0.0036438 | 0.0122031 | 0.0285187 | 22472452 |
| all-except-state-0 | 346/351 | 98.575% | 0.0036381 | 0.0135822 | 0.0281559 | 22836733 |
| all-except-state-2 | 346/351 | 98.575% | 0.0041968 | 0.0161056 | 0.0325053 | 22413052 |
| all-except-state-4 | 346/351 | 98.575% | 0.0030119 | 0.0117943 | 0.0222267 | 22424820 |
| all-except-state-7 | 348/351 | 99.145% | 0.0034312 | 0.0136314 | 0.0261222 | 23032188 |
| all-except-state-9 | 344/351 | 98.006% | 0.0041780 | 0.0171764 | 0.0395488 | 22243130 |
| all-except-state-11 | 344/351 | 98.006% | 0.0046398 | 0.0220654 | 0.0448669 | 21871584 |
| all-except-state-14 | 337/351 | 96.011% | 0.0066013 | 0.0298613 | 0.0525371 | 22305176 |
| all-except-state-16 | 344/351 | 98.006% | 0.0035693 | 0.0161944 | 0.0239636 | 22564280 |
| all-except-state-18 | 345/351 | 98.291% | 0.0059092 | 0.0165532 | 0.0313150 | 22599592 |
| all-except-state-21 | 339/351 | 96.581% | 0.0068999 | 0.0223865 | 0.0407720 | 22619353 |
| all-except-state-23 | 344/351 | 98.006% | 0.0038569 | 0.0141623 | 0.0243905 | 22595707 |
| all-except-state-25 | 345/351 | 98.291% | 0.0033671 | 0.0118258 | 0.0327768 | 22690340 |
| all-except-state-28 | 346/351 | 98.575% | 0.0036639 | 0.0129757 | 0.0285693 | 22887601 |
| all-except-state-30 | 345/351 | 98.291% | 0.0040554 | 0.0163560 | 0.0285363 | 22775089 |
| all-except-state-32 | 347/351 | 98.860% | 0.0040599 | 0.0159390 | 0.0277699 | 22579575 |
| all-except-state-35 | 345/351 | 98.291% | 0.0037329 | 0.0148116 | 0.0281839 | 22656459 |
| all-except-state-37 | 346/351 | 98.575% | 0.0036521 | 0.0130882 | 0.0281085 | 22531840 |
| all-except-state-39 | 346/351 | 98.575% | 0.0036562 | 0.0128374 | 0.0284304 | 22566026 |
| all-except-state-41 | 346/351 | 98.575% | 0.0036285 | 0.0123350 | 0.0280785 | 22738858 |
| all-except-state-44 | 346/351 | 98.575% | 0.0035845 | 0.0141184 | 0.0284906 | 22518273 |
| all-except-state-46 | 347/351 | 98.860% | 0.0036875 | 0.0131538 | 0.0283024 | 22598956 |
| all-except-state-48 | 344/351 | 98.006% | 0.0036743 | 0.0126146 | 0.0286096 | 22596849 |
| all-except-state-50 | 345/351 | 98.291% | 0.0036629 | 0.0122389 | 0.0285335 | 22571288 |
| all-history-restored | 346/351 | 98.575% | 0.0036438 | 0.0122031 | 0.0285187 | 22472452 |
| all-kv | 340/351 | 96.866% | 0.0077474 | 0.0362855 | 0.0476918 | 23146796 |
| control-restored | 343/351 | 97.721% | 0.0076610 | 0.0406445 | 0.0432017 | 50462720 |

Using all teacher histories brings p95 from .0406445 to .0122031. The recurrent inputs and earlier KV jointly matter. Correcting either alone was insufficient. Of the 23 isolated states, 11, 14 and 21 each raised p95 above .020. The interaction is nonlinear. Isolated contributions cannot be added. The original accuracy status remains a failure.

## Reproduction

From the checkout root with the Python environment activated, set W to the checkpoint, D to the original CPU reference root, P to the verified teacher boundary directory, Y to the captured suffix snapshot and Z to the maximum-length qualification snapshot.

```bash
M=models/autoports/nemotron_cascade
R=models.autoports.nemotron_cascade.reference
TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1 python "$M/job.py" --rev 971beb7fbe6 --timeout 3300 --idle 470 -- python -u -m "$R.max_device_history" "$W" "$D" "$P" "$Y" "$Z/adapter/max-cold.pt" --all-recurrent
```

The same diagnostic with `--cluster` produces the layer 14, 16 and 18 comparison in REPORT.md. Its separate snapshot started 20261228-093528 on c930581f81d. The all-recurrent pass repeated the all-history condition with identical overall and per-bucket statistics.
