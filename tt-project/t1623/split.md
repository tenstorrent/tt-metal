| block | arm | error at the op's output, % of the exact float32 op | same direction as the device's error (cosine) | device against this arm, % |
| --- | --- | --- | --- | --- |
| 0 | the device's op (dump) | 2.241 | 1 | 0 |
| 0 | bf16 only in the logits (Q.K^T over the head dim's 4 tiles, max subtraction) | 0.946 | 0.062 | 2.378 |
| 0 | bf16 only in the weights after the exp | 0.033 | -0.002 | 2.241 |
| 0 | bf16 only in the 32-key tile steps inside a K chunk (row sum, weights.V) | 0.251 | 0.028 | 2.248 |
| 0 | bf16 only in the running row sum, per K chunk | 1.612 | 0.171 | 2.512 |
| 0 | bf16 only in the running output, per K chunk | 1.163 | 0.160 | 2.360 |
| 24 | the device's op (dump) | 2.502 | 1 | 0 |
| 24 | bf16 only in the logits (Q.K^T over the head dim's 4 tiles, max subtraction) | 1.261 | 0.003 | 2.798 |
| 24 | bf16 only in the weights after the exp | 0.024 | 0.005 | 2.502 |
| 24 | bf16 only in the 32-key tile steps inside a K chunk (row sum, weights.V) | 0.285 | 0.021 | 2.511 |
| 24 | bf16 only in the running row sum, per K chunk | 1.468 | 0.032 | 2.833 |
| 24 | bf16 only in the running output, per K chunk | 1.111 | 0.078 | 2.671 |
