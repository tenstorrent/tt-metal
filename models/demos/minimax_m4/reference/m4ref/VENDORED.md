Vendored from `/data/handrews/minimax-m4/shared/m4ref` (the shared prefill/decode synthetic contract), 2026-12-14.
Byte-identical except `config.py` (DEFAULT_CONFIG -> the in-tree configs/MiniMax-M4/config.json, M4_CONFIG override)
and the run line in `selfcheck.py`. `tests/unit/test_m4_reference_sync.py` checks this when the shared copy is present.
Tests must not import this package for goldens: use `models/demos/minimax_m4/reference/golden.py` (the reference seam).
