# Task 1652: Flash softmax with a constant shift per block (row 7 build)

Design: /home/smarton/fasth3/private/flash-cuts/ROW7-DESIGN-1643.md (task 1643, branch 2bde8bc1c243).

## Step 1 rules (written 2026-12-09 about 10:20 EST, before any job)

Gate, per block (47 self-attention blocks of Flash; S_b = sqrt(128) * max|g_q| * max|g_k| from the weights):
a block qualifies for the constant shift when, over every sampled row of every read (10 s text 73,728 rows and
10 s first + last 77,824 rows, forwards 1, 3 and 6, 2 seeds, 2,048 sampled Q rows against all K, every head read):
- its highest row max <= S_b, and
- its lowest row max >= S_b - 60 + 10 (10 to spare), that is S_b - lowest row max <= 50.
The kernel's exp is good on [-88, 0.72]; the 60 is the design's window, the 10 is the margin of the spec.

Kill rule (never rewritten): fewer than 19 of 47 blocks qualify (under 50 ms a forward) AND candidate B's
per-row bound (|q_i| * max_j|k_j| * scale) is over 60 loose on more than 1 row in 10,000 in more than 27 blocks:
write that into row 7 of FLASH-BEYOND.txt and end, building nothing. The design's two other ways (first K chunk's
max plus a margin; exact max with no pass of its own) then need a written decision of the coordinator.

Candidate C read from the same data: full row max minus the max over the first K chunk; C dies if any sampled row's
full max is more than 30 over its first chunk's max.

## State

- (10:20 EST) nothing built or submitted yet.
