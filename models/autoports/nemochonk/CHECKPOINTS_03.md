# Earlier 149 KiB results at 01:38 UTC on 19 December

### Layer residuals at 1797643626-0772d752bc

Each program receives its FP32 reference input rounded to the device format. Decode uses position zero on independent pages. Prefill uses contiguous rows. All four chips agreed exactly on every output. Layer indices start at zero.

| Path | Passed | Min PCC | Max relative L2 | Layer at max L2 | Max absolute gain error |
|---|---:|---:|---:|---|---:|
| B1 | 72 | 0.9999634 | 0.85653% | DSA 30 | 0.06840% |
| B2 | 72 | 0.9999636 | 0.85653% | DSA 30 | 0.06838% |
| B4 | 72 | 0.9999632 | 0.85653% | DSA 30 | 0.06840% |
| B8 | 72 | 0.9999626 | 0.85653% | DSA 30 | 0.06840% |
| B16 | 72 | 0.9999666 | 0.85653% | DSA 30 | 0.06838% |
| T128 | 72 | 0.9999035 | 1.41345% | MoE 67 | 0.13703% |
| T4096 | 72 | 0.9998723 | 1.26275% | MoE 67 | 0.13525% |

## 1797643792-c7c9d85ebe

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer, marker effect +0.0091 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006852 | +0.006840 | 0.18% |
| GDP | 1.355965 | 2.129089 | +0.773124 | 63.69% |
| DSA | 0.471704 | 0.913941 | +0.442237 | 51.61% |
| Dense | 0.294960 | 0.363143 | +0.068183 | 81.22% |
| MoE | 2.129764 | 2.506184 | +0.376420 | 84.98% |
| Head | 0.417804 | 0.519750 | +0.101946 | 80.39% |
| Unassigned difference | 0.000000 | -0.003559 | -0.003559 | — |
| Uninterrupted | 4.670209 | 6.435400 | +1.765191 | 72.57% |

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0014 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006852 | +0.006840 | 0.18% |
| GDP | 1.355965 | 2.128280 | +0.772315 | 63.71% |
| DSA | 0.471704 | 0.919106 | +0.447402 | 51.32% |
| Dense | 0.294960 | 0.363322 | +0.068362 | 81.18% |
| MoE | 2.129764 | 2.505737 | +0.375973 | 85.00% |
| Head | 0.417804 | 0.519750 | +0.101946 | 80.39% |
| Isolated sampling | 0.000000 | 0.039980 | +0.039980 | — |
| Unassigned difference | 0.000000 | -0.020326 | -0.020326 | — |
| Uninterrupted | 4.670209 | 6.462700 | +1.792491 | 72.26% |

### forward B1 C4096, 10.00 experts per layer, marker effect +0.0041 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006852 | +0.006840 | 0.18% |
| GDP | 1.355965 | 2.129184 | +0.773219 | 63.68% |
| DSA | 0.357016 | 0.750620 | +0.393604 | 47.56% |
| Dense | 0.294960 | 0.363266 | +0.068306 | 81.20% |
| MoE | 2.129764 | 2.509566 | +0.379802 | 84.87% |
| Head | 0.417804 | 0.519750 | +0.101946 | 80.39% |
| Unassigned difference | 0.000000 | -0.000739 | -0.000739 | — |
| Uninterrupted | 4.555521 | 6.278500 | +1.722979 | 72.56% |

### feedback B1 C4096, 10.00 experts per layer, marker effect +0.0015 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006852 | +0.006840 | 0.18% |
| GDP | 1.355965 | 2.128272 | +0.772307 | 63.71% |
| DSA | 0.357016 | 0.751044 | +0.394028 | 47.54% |
| Dense | 0.294960 | 0.363168 | +0.068208 | 81.22% |
| MoE | 2.129764 | 2.508721 | +0.378957 | 84.89% |
| Head | 0.417804 | 0.519750 | +0.101946 | 80.39% |
| Isolated sampling | 0.000000 | 0.039980 | +0.039980 | — |
| Unassigned difference | 0.000000 | -0.020386 | -0.020386 | — |
| Uninterrupted | 4.555521 | 6.297400 | +1.741879 | 72.34% |

## 1797643848-1413d4534e

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 58.07 experts per layer, marker effect -0.0019 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.276672 | +1.712627 | 47.73% |
| DSA | 0.963176 | 2.244450 | +1.281274 | 42.91% |
| Dense | 0.294960 | 0.471611 | +0.176651 | 62.54% |
| MoE | 5.747356 | 10.598244 | +4.850888 | 54.23% |
| Head | 0.417804 | 0.602027 | +0.184223 | 69.40% |
| Unassigned difference | 0.000000 | 0.049580 | +0.049580 | — |
| Uninterrupted | 8.987533 | 17.256900 | +8.269367 | 52.08% |

### feedback B16 C32768, 124.67 experts per layer, marker effect -0.0102 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.271645 | +1.707600 | 47.81% |
| DSA | 0.963176 | 2.255408 | +1.292232 | 42.71% |
| Dense | 0.294960 | 0.471659 | +0.176699 | 62.54% |
| MoE | 10.760644 | 14.188722 | +3.428078 | 75.84% |
| Head | 0.417804 | 0.602027 | +0.184223 | 69.40% |
| Isolated sampling | 0.000000 | 0.186904 | +0.186904 | — |
| Unassigned difference | 0.000000 | 0.153820 | +0.153820 | — |
| Uninterrupted | 14.000821 | 21.144500 | +7.143679 | 66.21% |

### forward B16 C4096, 56.86 experts per layer, marker effect +0.0031 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.275954 | +1.711909 | 47.74% |
| DSA | 0.504424 | 1.549670 | +1.045246 | 32.55% |
| Dense | 0.294960 | 0.471550 | +0.176590 | 62.55% |
| MoE | 5.656780 | 10.568129 | +4.911349 | 53.53% |
| Head | 0.417804 | 0.602027 | +0.184223 | 69.40% |
| Unassigned difference | 0.000000 | 0.019255 | +0.019255 | — |
| Uninterrupted | 8.438205 | 16.500900 | +8.062695 | 51.14% |

### feedback B16 C4096, 123.53 experts per layer, marker effect -0.0130 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.271898 | +1.707853 | 47.80% |
| DSA | 0.504424 | 1.549735 | +1.045311 | 32.55% |
| Dense | 0.294960 | 0.471715 | +0.176755 | 62.53% |
| MoE | 10.674484 | 14.071000 | +3.396516 | 75.86% |
| Head | 0.417804 | 0.602027 | +0.184223 | 69.40% |
| Isolated sampling | 0.000000 | 0.186904 | +0.186904 | — |
| Unassigned difference | 0.000000 | 0.185605 | +0.185605 | — |
| Uninterrupted | 13.455909 | 20.353200 | +6.897291 | 66.11% |

## 1797643955-1413d4534e

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000138 | +0.000138 | — |
| GDP | 0.000849 | 0.013442 | +0.012593 | 6.31% |
| DSA | 0.000134 | 0.003189 | +0.003054 | 4.21% |
| Dense | 0.000127 | 0.001715 | +0.001588 | 7.41% |
| MoE | 0.001335 | 0.035799 | +0.034464 | 3.73% |
| Head | 0.000003 | 0.000539 | +0.000536 | 0.49% |
| Unassigned difference | 0.000000 | -0.007974 | -0.007974 | — |
| Uninterrupted | 0.002447 | 0.046847 | +0.044400 | 5.22% |

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.001948 | +0.001948 | — |
| GDP | 0.027157 | 0.121864 | +0.094707 | 22.28% |
| DSA | 0.005683 | 0.076586 | +0.070903 | 7.42% |
| Dense | 0.004067 | 0.015979 | +0.011912 | 25.45% |
| MoE | 0.042706 | 0.215262 | +0.172557 | 19.84% |
| Head | 0.000003 | 0.000546 | +0.000544 | 0.48% |
| Unassigned difference | 0.000000 | -0.008418 | -0.008418 | — |
| Uninterrupted | 0.079615 | 0.423767 | +0.344152 | 18.79% |

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.016163 | +0.016163 | — |
| GDP | 0.217256 | 0.977020 | +0.759764 | 22.24% |
| DSA | 0.055148 | 0.921608 | +0.866461 | 5.98% |
| Dense | 0.032538 | 0.128851 | +0.096313 | 25.25% |
| MoE | 0.341645 | 1.722468 | +1.380823 | 19.83% |
| Head | 0.000003 | 0.000551 | +0.000548 | 0.48% |
| Unassigned difference | 0.000000 | -0.059907 | -0.059907 | — |
| Uninterrupted | 0.646590 | 3.706754 | +3.060165 | 17.44% |

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 6632 | 2.509 | 21.757 | 21.790 | 52.540 | 41.41% |
| 4096 | 512 | 9486 | 10.030 | 29.434 | 29.466 | 109.967 | 26.77% |
| 4096 | 2048 | 11988 | 40.134 | 36.177 | 36.210 | 277.675 | 14.45% |
| 4096 | 4096 | 12579 | 80.321 | 37.791 | 37.823 | 445.715 | 18.02% |
| 28672 | 128 | 6305 | 2.552 | 20.977 | 21.403 | 57.238 | 36.65% |
| 28672 | 512 | 9884 | 10.200 | 30.602 | 31.028 | 120.784 | 25.34% |
| 28672 | 2048 | 11850 | 40.812 | 35.905 | 36.331 | 301.180 | 13.55% |
| 28672 | 4096 | 12455 | 81.677 | 37.556 | 37.982 | 487.943 | 16.74% |
