**v1.0, 8 forwards, 6 s, seeds 0-4: VBench gap to dense (0-1 scale) and verdict**

| arm | share kept | sparse step x dense | whole clip s | subject | background | imaging | motion | look | verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1.00 | 9.85 | 0.961 | 0.963 | 0.709 | 0.99215 | - | reference |
| d1 | 23.4% | 1.36 | 7.79 | -0.006 | +0.004 | -0.006 | -0.00044 | clean | pass |
| card13 | 21.1% | 1.40 | 7.92 | -0.003 | +0.005 | -0.003 | -0.00040 | clean | pass |
| card10 | 18.5% | 1.42 | 7.80 | -0.000 | +0.006 | -0.001 | -0.00049 **lower** | clean | lower on motion |
| c@1.68 | 13.0% | 1.47 | 7.66 | -0.002 | +0.005 | +0.002 | -0.00053 **lower** | clean | lower on motion |
| c@1.97 | 10.0% | 1.50 | 7.77 | -0.000 | -0.001 | +0.007 | -0.00054 **lower** | clean | lower on motion |
| wf10 | 18.7% | 1.40 | 7.72 | +0.000 | +0.007 | -0.007 | -0.00083 **lower** | clean | lower on motion |

**v1.0, 4 forwards, 6 s, seeds 0-4: VBench gap to dense (0-1 scale) and verdict**

| arm | share kept | sparse step x dense | whole clip s | subject | background | imaging | look | verdict |
|---|---|---|---|---|---|---|---|---|
| dense | - | 1.00 | 5.83 | 0.964 | 0.975 | 0.710 | - | reference |
| d1 | 23.6% | 1.36 | 4.62 | -0.003 | -0.003 | -0.002 | clean | pass |
| card13 | 21.2% | 1.40 | 4.59 | -0.001 | -0.007 **lower** | -0.007 | clean | lower on background |
| card10 | 18.6% | 1.42 | 4.59 | -0.002 | -0.009 **lower** | -0.007 | clean | lower on background |
| c@1.68 | 13.1% | 1.47 | 4.44 | -0.006 | -0.004 | -0.001 | clean | pass |
| c@1.97 | 10.1% | 1.50 | 4.38 | -0.006 | -0.005 | -0.000 | clean | pass |
| wf10 | 18.7% | 1.40 | 4.26 | +0.003 | -0.000 | -0.012 **lower** | clean | lower on imaging |

A bare number is within spread (the gap is no larger than dense's seed-to-seed sd); the dense row shows dense's mean score. pass = not lower than dense on every scored dimension, look clean.
