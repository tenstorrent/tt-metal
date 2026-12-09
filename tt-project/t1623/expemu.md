| block | arm | error at the op's output, % of the exact float32 op | same direction as the device's error (cosine) | device against this arm, % |
| --- | --- | --- | --- | --- |
| 0 | the device's op (dump) | 2.241 | 1 | 0 |
| 0 | fast exp alone (Schraudolph, as the kernel's main exp) | 0.419 | 0.117 | 2.232 |
| 0 | bf16 accumulation alone (exact exp) | 1.977 | 0.267 | 2.555 |
| 0 | both: the device emulation | 1.996 | 0.286 | 2.531 |
| 24 | the device's op (dump) | 2.502 | 1 | 0 |
| 24 | fast exp alone (Schraudolph, as the kernel's main exp) | 0.531 | 0.145 | 2.485 |
| 24 | bf16 accumulation alone (exact exp) | 1.897 | 0.076 | 3.009 |
| 24 | both: the device emulation | 1.896 | 0.119 | 2.945 |
