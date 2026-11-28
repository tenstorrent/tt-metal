#!/usr/bin/env python3
"""t899 stack model for tt-project/t879/GAP.md section 4 (10 s clip, 1344x768). No measurement: arithmetic on recorded numbers.

clip = stages + dense steps x dense + sparse steps x sparse + low-res steps x low + 0.21 s (switch, if low-res)

What changed against t879's model (clip = stages + full x step + low x 0.44 x step + 0.21):
- a low-res first step runs dense on ltx-rt (pipeline_minimax_h3.py:3504), so cuts inside the sparse call do not act on it;
  only the non-attention cuts do, at 0.44 of their full-res size;
- dense steps (NVIDIA's dense first forward, #863's 3 dense steps) are their own term;
- 2 dense layers cost 2/48 of (dense - sparse) on a sparse step;
- the plan cache cannot act on the first sparse step of a clip.
"""
TARGET = 3.732
ROWS = [
    # name, sparse, dense, low, stages, plan-cache ms a step (not on the first sparse step)
    ("landed", 1.414, 1.886, 0.623, 1.83, 0.0),
    # A + A2 80 (sparse only); matmuls 154 + to_out 30 (every step, x 0.44 on a low-res step); clip join -0.014 (#864)
    ("in flight", 1.414 - 0.080 - 0.184, 1.886 - 0.184, 0.623 - 0.44 * 0.184, 1.83 - 0.014, 0.0),
    # plan cache 76 (#901) + C1 20 (cheaper member-table build, 0.4 ms a call, #904) + D 5.5 (#873's ceiling) + F 12.5
    # + 10% kept 126 (#900); VAE -0.3. Not in: building the member tables in the reader (up to 35 in place of C1's 20).
    ("sized only", 1.150 - 0.020 - 0.0055 - 0.0125 - 0.126 - 0.076, 1.702, 0.542, 1.816 - 0.3, 0.076),
    # + B2 38 (model mean, #905; bound 48) + E 91 (blocked on L1)
    ("+B2,E", 0.910 - 0.038 - 0.091, 1.702, 0.542, 1.516, 0.076),
]


def clip(row, dense=0, sparse=0, low=0, dense_layers=0):
    _, s, d, lo, stages, plan = row
    layer = dense_layers / 48.0 * (d - s)
    t = stages + dense * d + sparse * (s + layer) + low * lo + (0.21 if low else 0.0)
    return t + (plan if sparse else 0.0)


COLS = [
    ("8f", dict(sparse=8)),
    ("8f low2", dict(low=2, sparse=6)),
    ("8f low4", dict(low=4, sparse=4)),
    ("8f 3 dense (#863)", dict(dense=3, sparse=5)),
    ("4f", dict(sparse=4)),
    ("4f NVIDIA policy", dict(dense=1, sparse=3, dense_layers=2)),
    ("4f low2", dict(low=2, sparse=2)),
]
for row in ROWS:
    print(
        "%-10s sparse %.3f dense %.3f low %.3f stages %.2f: " % row[:5]
        + " | ".join("%s %.2f" % (n, clip(row, **k)) for n, k in COLS)
    )
print("measured: 8f 13.15/13.22, 8f low2 11.80, 8f low4 10.24, 4f 7.50, 4f low2 6.13;")
print("          4f NVIDIA policy 8.66 on busy blx04 with VAE 2.07 (job 811) = 7.97 with the quiet VAE 1.38")
# like for like: full H3 + FastH3 Preview dense-datafree (#790 jobs 789, 840): sparse 1.586, dense 2.245, first dense forward 2.329 - 1.706 = 0.623 over sparse
fh = ("FastH3", 1.586, 2.245, 0.0, 1.83, 0.0)
print("FastH3 Preview, quiet stages 1.83: 4f all sparse %.2f | 4f NVIDIA policy %.2f" % (clip(fh, sparse=4), clip(fh, sparse=4) + 0.623 + 3 * 2 / 48.0 * (2.245 - 1.586)))
print("FastH3 Preview measured (busy host, VAE 1.93, text 0.36): 8.874 all sparse; + 0.623 + 0.082 = %.2f with NVIDIA's policy (estimate)" % (8.874 + 0.623 + 3 * 2 / 48.0 * 0.659))
fh2 = ("FastH3 cuts", 1.586 - 0.080 - 0.240, 2.245, 0.0, 1.816 - 0.3, 0.076)
print("FastH3 Preview with A + A2 and every sized ceiling of the sparse call, VAE -0.3: 4f NVIDIA policy %.2f" % clip(fh2, dense=1, sparse=3, dense_layers=2))
# budgets: what a full-res sparse step may cost for the clip to be 3.7 s
for name, stages, low in [
    ("stages today", 1.83, None),
    ("VAE at its device part 0.81", 1.83 - 1.384 + 0.81, None),
    ("VAE 0.70 (NVIDIA's 0.36 x 243/124, assumption)", 1.83 - 1.384 + 0.70, None),
    ("first half low-res (0.542 a low step), stages today", 1.83 + 0.21, 0.542),
    ("first half low-res, VAE -0.3", 1.53 + 0.21, 0.542),
    ("first half low-res, VAE 0.70", 1.83 - 1.384 + 0.70 + 0.21, 0.542),
]:
    out = []
    for n in (4, 8):
        full = n if low is None else n // 2
        left = 3.7 - stages - (0 if low is None else (n // 2) * low)
        out.append("%df %d ms" % (n, round(1000 * left / full)))
    print("budget %-52s %s" % (name, "  ".join(out)))
for label, row in (("sized only", ROWS[2]), ("+B2,E", ROWS[3])):
    r = (row[0], row[1], row[2], row[3], 1.83 - 1.384 + 0.70 + (-0.014), row[5])
    print("best case 4f low2, %s, VAE 0.70: %.2f  (gap %.2f)" % (label, clip(r, low=2, sparse=2), clip(r, low=2, sparse=2) - TARGET))
