# PM.1: mhc_post's FFN_FEED port cores past the matmul cap (FFN_FEED_PORTS=beyond)

Change: fork option `ttnn.bringup.mhc_post(..., feed_ports_beyond=True)`: the feed's 2 x FFN_FEED_LINKS port cores
(fabric reader / sender, no matmul) sit in column 11 (rows 9..6, the same logical cores on every chip) instead of the
11 x 10 cap's last column; the merge / norm / stats units split over all 110 cap cores. Setting FFN_FEED_PORTS
(beyond | grid; tt/settings.py), passed per call (tt/model.py `_ffn_feed_kwargs`, tt/ffn_feed.ports_beyond); the
feed's global semaphores now cover the whole 12 x 10 grid. Bit-identical outputs.

## Op level (8x4, fast + v2, feed 2 links, device profiler, slowest chip, median of 6)

| rows a chip | units (B) | grid us | beyond us |
|---|---|---|---|
| 160 (5120 chunk) | 100 (B 8): 1 a core either way | 136.6 | 136.2 |
| 256 (8192 chunk) | 216 (B 6): 106 cores -> 4 cores with 3; 110 cores -> <= 2 | 239.0 | 209.3 |

## Model A/B at 8192 (packed, p139264, DECODER_SKIP=decode, LADDER_SERVING=0; grid -> beyond)

| case | steady wall ms | resumed wall ms | device ms steady / resumed | attn_residual ms steady / resumed |
|---|---|---|---|---|
| 4x2k | 99.4 -> 98.4 | 99.4 -> 98.1 | 87.22 -> 86.79 / 87.42 -> 87.17 | 5.87 -> 4.91 / 6.01 -> 5.10 |
| 4x1792s | 100.0 -> 98.9 | 101.1 -> 100.1 | 88.57 -> 88.08 / 90.00 -> 88.43 | 5.85 -> 5.10 / 5.98 -> 5.34 |
| 8x1k | 104.7 -> 101.7 | 104.0 -> 101.8 | 91.38 -> 90.79 / 89.54 -> 89.19 | 5.43 -> 5.46 / 5.87 -> 5.36 |

At 5120 (the gate's chunk) no change is expected (the op probe: 136.6 vs 136.2 us).

## Checks on the change
- Bit-identity: tests/test_mhc_post_ports_beyond.py (resident mesh): [64, 640], [160, 5120], [256, 5120], [640, 1280],
  every output equal, 3 repeated beyond calls: 4 / 4.
- Packed 8192 fast tier: isolation exact (0 differing outputs), 0 builds after compile, wall 129.5 s (a first run that
  loaded the model inside the test took 450 s > 330 s: the load counted; re-run with the model held passed).
- Strict no-rebuild (NO_REBUILD_PACKED_STRICT=1): lanes8x1k, lanes8mix, single8192: 0 builds each.
- `measure --task PM.1`: under the resident runner only test_skip_positions runs (F285): rc 0.

## For the owner / orchestrator
- tasks.yaml PM.1 `ab.change` / `ab.env` are empty: the A/B needs `FFN_FEED_PORTS: beyond` (change) and `grid`
  (old) to compare the switch; the A/B rung is 5120 `last`, where the expected change is ~0; the gain is at 8192.
- FFN_FEED_PORTS is read per call, but bringup/hooks.py `batch_call_settings` is outside this task's paths: a held
  model snapshot keeps the load's value, so a run with the other value takes a fresh load (F269), as above.
