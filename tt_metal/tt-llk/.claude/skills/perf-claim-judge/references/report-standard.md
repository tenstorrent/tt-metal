# Report standard

Every perf-claim report has these sections, in this order. A section with no data says so and why.

## 1. System under test

- Base commit and head commit (target base, not the PR's old base).
- SFPI version, architecture, board SKU, CI workflow and run IDs.
- Harness flags: asserts on or off, speed of light on or off, run types, instruction prefetch and branch predictor state.

## 2. Method

- Runs per arm (two or more) and the noise floor of each arm: points where its own runs disagree.
- Code positions or layout seeds, if used.
- Statistic per test family (module × marker × run type): geomean of new/old with a bootstrap 95 % CI,
  median, p10, p90, and points better or worse by the gate rule (more than 2 % and more than 30 cycles).
- `scripts/judge_compare.py` gives all of these. Do not hand-compute them.

## 3. Claims

| Claim (from the PR) | Measured | Verdict |
|---|---|---|

One row per claim. Use the PR's own words for the claim.

## 4. Held-out configs and regressions

- The same statistics for the configs the PR did not claim.
- Every family or point that got slower, with its size.

## 5. Product impact

- The op in ttnn, on the shapes real models use.
- The op's share of a model token, and the expected token-time change.

## 6. Where the gain is

- Gain per layer of the split, per family.
- Gain per thread (ISOLATE run types), when they ran.
- Mechanism, and whether a simulator agrees.

## 7. Smallest change

- Pareto table: layers kept, lines of product code, lines of tests, gain kept per family.
- The recommended stack, and what the dropped layers do (bug fix, new feature, small step).

## 8. Code size

- `TEXT_SIZE` change per family, next to the cycle change.

## 9. Limits

- What did not run (for example ttnn tests, per-layer functional runs, other architectures).
- What would change the verdict.

# PR description

Every perf PR the judge writes has this shape, and nothing else:

- **Title:** `[LLK][BH]` or `[LLK][WH]`, the op, the measured gain, then what changed.
  Example: `[LLK][BH] Pack untilize −44 %: PACR address modes and one L1 stream per face pair`.
- **Perf:** the table first: every perf point of each test, geomean change with its 95 % CI for TILE_LOOP and
  KERNEL, points faster and slower.
- **How:** a few short bullets in plain words for a reader who does not know the kernel: first one line on what
  the op does, then **Before:** / **After:** with the counts from the trace (for example "183 instructions per tile,
  of which 32 copy data" → "48"). Name an instruction only after saying what it does. No long text.
- **Sources:** the CI run links (before and after, two runs each), and one line per cycle-exact simulation with
  the counts that explain the gain.
- **Repro:** the commands that measure base and PR on a board.

Do not add a commit list, a risk section, a stack section or a generated-by footer.
