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
