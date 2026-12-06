
## Scope

The change covers the single path and the owned-keys dynamic glued call (HISTORY_FORMAT=bfp4, the shipped path).

The non-owned-keys glued branch (HISTORY_FORMAT=bf16 only) keeps q chunk 32. No isolation test runs that branch,
so the gate's F339 reach check could not cover a change there.

The candidate source (layer 20) and the re-index layers keep the old q chunk.
