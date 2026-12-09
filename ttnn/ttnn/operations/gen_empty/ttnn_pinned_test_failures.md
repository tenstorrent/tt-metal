# gen_empty: failing call forms

Probe of 9 Dec 2026 (ttnn.empty answers, gen_empty refuses): gen_empty(ttnn.Shape([1, 2, 3, 50]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> ValueError: gen_empty: shape must be a list/tuple of 4 ints, got Shape([1, 2, 3, 50]).
The tracker run reports 53 failing tests of ttnn on ttnn.empty calls (for one: shape got Shape([50])).
