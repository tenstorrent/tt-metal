# ttnn call forms of ttnn's own unit tests that g6_arange refused (run of 2026-12-07, shim with the fallback off for the op; the shim ran ttnn.arange for each of them)

Count = number of refused calls. Sample = the first refused call form (shapes, dtypes, layouts, memory configs, arguments).

| Count | Refusal | Sample call form |
|---|---|---|
| 340 | ValueError: g6_arange: dtype must be ttnn.float32 or ttnn.uint32, got DataType.BFLOAT16 | ('arange', (4, 100, 1), (('device', 'MeshDevice(1x1 grid, 1 devices)'), ('dtype', 'DataType.BFLOAT16'))) |
| 177 | TypeError: g6_arange() missing 1 required keyword-only argument: 'dtype' | ('arange', (4, 100, 1), (('device', 'MeshDevice(1x1 grid, 1 devices)'), ('layout', 'Layout.TILE'))) |
| 14 | ValueError: g6_arange: start == end gives an empty result | ('arange', (0, 0, 1), (('device', 'MeshDevice(1x1 grid, 1 devices)'), ('dtype', 'DataType.BFLOAT16'))) |
| 2 | TypeError: g6_arange() missing 2 required keyword-only arguments: 'dtype' and 'device' | ('arange', (0, 10, 3), ()) |
| 1 | TypeError: g6_arange() missing 1 required positional argument: 'end' | ('arange', (10,), ()) |
