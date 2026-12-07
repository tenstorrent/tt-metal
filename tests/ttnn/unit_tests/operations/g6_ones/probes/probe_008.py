import ttnn, torch


def d(t):
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} dtype={t.dtype} layout={t.layout} st={t.storage_type()}"


TD = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.bfloat8_b: torch.float32,
    ttnn.bfloat4_b: torch.float32,
    ttnn.uint8: torch.uint8,
    ttnn.uint16: torch.uint16,
    ttnn.uint32: torch.uint32,
    ttnn.int32: torch.int32,
    ttnn.int8: torch.int8,
}
for dt in TD:
    for lay in [None, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        for shp in [(3, 5), (), (0, 4), (2, 3, 40)]:
            try:
                s = ttnn.ones(shp, dtype=dt, layout=lay)
                a = d(s)
                sv = ttnn.to_torch(s)
            except Exception as e:
                a = "ERR " + type(e).__name__ + " " + str(e)[:80].replace("\n", " ")
                sv = None
            try:
                l = (
                    lay
                    if lay is not None
                    else (ttnn.TILE_LAYOUT if dt in (ttnn.bfloat8_b, ttnn.bfloat4_b) else ttnn.ROW_MAJOR_LAYOUT)
                )
                m = ttnn.from_torch(torch.ones(shp, dtype=TD[dt]), dtype=dt, layout=l)
                b = d(m)
                mv = ttnn.to_torch(m)
            except Exception as e:
                b = "ERR " + type(e).__name__ + " " + str(e)[:80].replace("\n", " ")
                mv = None
            eq = a == b and (sv is None or (sv.dtype == mv.dtype and torch.equal(sv, mv)))
            if not eq:
                print("P DIFF", dt, lay, shp, "|", a, "|", b)
print("P done")
print(
    "P hash",
    hash(ttnn.DRAM_MEMORY_CONFIG) == hash(ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)),
)
