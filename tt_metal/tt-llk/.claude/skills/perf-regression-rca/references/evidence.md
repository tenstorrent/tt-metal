# Evidence and the PR comment

| Strength | Evidence |
|---|---|
| Proof | Simulator = card on both arms, a trace that shows the mechanism, and a causal arm that removes the delta |
| Strong | Card A/B with equal work counts, plus a matching signature from `mechanisms.md` |
| Weak | Card numbers only, or a mechanism that fits without a trace |

Give the strength with the verdict. A weak case is UNEXPLAINED for an author.

## Numbers

- Every number has a source: CI run id, simulator run name, or card + date.
- Quote the flagged marker, run type and config, as the gate does.
- Give per-tile and total: "+2.5 cy/tile × 128 tiles = +225 cycles".
- Measure base and head of the PR's own branch point.

## The comment

Public: follow [internal.md](internal.md), "Public output". Short sentences, active voice, one
idea per sentence. Structure (the #61665 comment, issuecomment-7362347651, is the model):

1. `## Why <test> reads slower on <arch> in this PR`
2. **Short answer:** the verdict in two to four sentences: which change, which mechanism, extra
   work or not.
3. How it was reproduced, one line, and the config.
4. The split of causes: crossed arms table (arm, LLK code, test argument, cycles).
5. Where the cycles go: the chain, a per-tile table base against head, the bottleneck.
6. What this means for the PR: verdict and reason.
7. Causal check and fixes tried: base, head, head − base per arm, and why each fix is or is not a
   fix (its cost on base).

Run `python3 scripts/public_lint.py <draft.md>` before anyone posts it.
