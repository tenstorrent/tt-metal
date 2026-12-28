# FP32 suffix sensitivity on the qualified device capture

I used the 6b99aafd2d2 suffix capture from 20261228-051939. Each row starts with the exact FP32 activation after the indicated block, computes all following blocks over the last 1,024 tokens in FP32, and changes only the indicated earlier histories. All 351 scored positions are identical across runs. A row marked “all later” keeps every QB2 attention and recurrent history after the cut. All other runs use the verified teacher context except for the named keys and values. The anchor is identical to the [study on 269cf256a5a](../reference/MAX_CONTEXT.md). The last column shows the p95 on that earlier build when available. The high count is the number of positions over .020 KL. Shared counts how many of those are also above .020 on the original QB2 logits.

| Earlier device history | Start after | Seconds | Matches | Mean KL | p95 KL | Worst bucket p95 | High | Shared | Earlier p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K 12 | 11 | 195.42 | 340 | 0.00802721845 | 0.0417675771 | 0.0497754023 | 36 | 23 | .043059 |
| V 12 | 11 | 187.67 | 350 | 0.00089524118 | 0.00146531655 | 0.00433617768 | 4 | 2 | .001946 |
| KV 12 | 11 | 192.90 | 342 | 0.00806289681 | 0.0410429938 | 0.0544593172 | 33 | 21 | .043039 |
| KV 19 | 18 | 150.99 | 340 | 0.00623970224 | 0.0266555762 | 0.0339285817 | 19 | 12 | .029972 |
| KV 26 | 25 | 122.04 | 341 | 0.00346294372 | 0.0162240641 | 0.0325808069 | 17 | 12 | .021228 |
| All later | 26 | 82.08 | 345 | 0.00335591906 | 0.0132898298 | 0.0147298005 | 11 | 8 | .012111 |
| All later | 25 | 122.03 | 339 | 0.00584171964 | 0.0376526704 | 0.0537897636 | 24 | 18 | .031581 |
| All later | 18 | 137.71 | 335 | 0.00788139109 | 0.0351493268 | 0.0471993438 | 29 | 22 | .040949 |
| All later | 19 | 107.92 | 339 | 0.00683962032 | 0.0299077849 | 0.0410326864 | 20 | 15 | .027067 |
| None | 11 | 184.05 | 351 | 1.21057201e-11 | 4.38422858e-11 | 5.65966701e-11 | 0 | 0 | — |

## Reproduction

Run from the checkout root with revision 670b9baad37. Use the original checkpoint W, the FP32 teacher directory D, the verified later states P, the device suffix capture Y, and B containing the associated output of `reference.max_study` for the baseline and the device boundaries. Times above exclude process startup. The earlier all-restored experiment used the embedding as input, so its result is omitted from the post-11 row.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
R=models.autoports.nemotron_cascade.reference
cascade_suffix_history() {
    nice -n 18 python -u -m "$R.max_history" "$W" "$D" "$P" "$Y" "$B" --threads 8 "$@"
}
cascade_suffix_history --after 11 --exact-kv 19 26 33 42 --exact-value 12 --exact-state 14 16 18 21 23 25 28 30 32 35 37 39 41 44 46 48 50
cascade_suffix_history --after 11 --exact-kv 19 26 33 42 --exact-key 12 --exact-state 14 16 18 21 23 25 28 30 32 35 37 39 41 44 46 48 50
cascade_suffix_history --after 11 --exact-kv 19 26 33 42 --exact-state 14 16 18 21 23 25 28 30 32 35 37 39 41 44 46 48 50
cascade_suffix_history --after 18 --exact-kv 26 33 42 --exact-state 21 23 25 28 30 32 35 37 39 41 44 46 48 50
cascade_suffix_history --after 25 --exact-kv 33 42 --exact-state 28 30 32 35 37 39 41 44 46 48 50
cascade_suffix_history --after 26
cascade_suffix_history --after 25
cascade_suffix_history --after 18
cascade_suffix_history --after 19
cascade_suffix_history --after 11 --exact-kv 12 19 26 33 42 --exact-state 14 16 18 21 23 25 28 30 32 35 37 39 41 44 46 48 50
```

## Sensitivity to smaller stored errors

For each of the six attention histories, 23 convolution histories and 23 recurrent states, let D be the value from the QB2 capture and T be the teacher value. Up through the indicated layer I use T + f (D − T). The fraction f is in the second column. I use the exact D and T tensors for f = 1 and f = 0 respectively. For attention the substitution stops immediately before position 1,047,552. The suffix starts with the embedding, recomputes every layer in FP32 on 1,024 tokens and uses the actual expert choices for the perturbed inputs. Scored route changes count the times a set of six expert IDs differs from the teacher over 351 positions across all expert layers. Affected counts distinct positions with such a change. Earlier layer errors can be amplified by later discrete choices.

These trials use the same eight CPU threads as the depth study above. They measure sensitivity to a specific direction of error. A different arithmetic format could change both magnitude and direction. These are conditional estimates, with no claim that a change of a given number of bits would achieve any row.

| Through | f | Seconds | Changed sets | Affected | Matches | Mean KL | p95 KL | Largest bucket p95 | Rows above .020 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 51 | 1 | 245.20 | 988 | 250 | 341 | 0.009927889 | 0.05175746 | 0.05839591 | 41 |
| 51 | 0.75 | 326.78 | 882 | 231 | 341 | 0.008050981 | 0.04004389 | 0.04175178 | 31 |
| 51 | 0.5 | 258.82 | 740 | 196 | 339 | 0.006286926 | 0.04042722 | 0.04436875 | 26 |
| 51 | 0.25 | 300.13 | 562 | 164 | 345 | 0.004572297 | 0.02322013 | 0.04363943 | 19 |
| 51 | 0.125 | 239.00 | 462 | 133 | 345 | 0.00331534 | 0.01505811 | 0.02592235 | 15 |
| 51 | 0 | 270.20 | 0 | 0 | 351 | 1.618182e-09 | 5.151073e-09 | 9.560806e-09 | 0 |
| 18 | 0.25 | 241.60 | 783 | 227 | 337 | 0.01069466 | 0.04397345 | 0.05345318 | 36 |
| 18 | 0 | 260.63 | 638 | 200 | 336 | 0.008756592 | 0.04012278 | 0.076487 | 32 |
| 19 | 0.25 | 243.41 | 725 | 221 | 337 | 0.01007416 | 0.03869775 | 0.06308116 | 30 |
| 19 | 0 | 242.60 | 504 | 190 | 339 | 0.006838664 | 0.02990163 | 0.04105689 | 20 |
| 25 | 0.25 | 244.53 | 721 | 223 | 340 | 0.007584186 | 0.04154551 | 0.05677126 | 33 |
| 25 | 0 | 238.42 | 443 | 173 | 339 | 0.005841255 | 0.03765442 | 0.0537094 | 24 |
| 26 | 0.25 | 231.69 | 649 | 194 | 343 | 0.006656207 | 0.02952451 | 0.04379968 | 25 |
| 26 | 0 | 222.07 | 272 | 123 | 345 | 0.003355664 | 0.01328965 | 0.01473193 | 11 |

Repeat under commit 5bc95f7782b with the same captures and environment as above.

```bash
cascade_scale_history() {
    nice -n 18 python -u -m "$R.max_history_scale" "$W" "$D" "$P" "$Y" "$B" --threads 8 --through "$1" --retain "$2"
}
for f in 1 0 0.5 0.25 0.125 0.75
do
    cascade_scale_history 51 "$f"
done
for f in 0 0.25
do
    for end in 18 19 25 26
    do
        cascade_scale_history "$end" "$f"
    done
done
```

## Recurrent histories at layers 28, 30 and 32

Additional CPU runs with the same captures, weights and masks. The first three start with all later histories from the device, varying the exact starting residual. The final two hold that starting point at post-26. One retains only the device recurrent and convolution states for those three layers. The other retains only device histories after 32. In both cases all remaining earlier history comes from the teacher. With both groups of histories taken from the device, the original post-26 control had 345 matches and p95 .0132898.

| Earlier device history | Start after | Seconds | Matches | Mean KL | p95 KL | Worst bucket p95 | High | Shared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All later | 28 | 59.30 | 346 | 0.0024066653 | 0.0079206535 | 0.0087976975 | 10 | 7 |
| All later | 30 | 57.21 | 346 | 0.0029192808 | 0.0096522011 | 0.01099897 | 10 | 6 |
| All later | 32 | 57.93 | 346 | 0.002138417 | 0.006304788 | 0.010710866 | 7 | 4 |
| Only 28, 30, 32 | 26 | 59.40 | 347 | 0.0017412757 | 0.0059077056 | 0.012028122 | 8 | 6 |
| Only after 32 | 26 | 59.29 | 346 | 0.0021383999 | 0.0063047168 | 0.010710936 | 7 | 4 |

Use the function above with the following arguments.

```bash
cascade_suffix_history --after 28
cascade_suffix_history --after 30
cascade_suffix_history --after 32
cascade_suffix_history --after 26 --exact-kv 33 42 --exact-state 35 37 39 41 44 46 48 50
cascade_suffix_history --after 26 --exact-state 28 30 32
```
