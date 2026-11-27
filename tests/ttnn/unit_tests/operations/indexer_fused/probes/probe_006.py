import json, gc, ttnn
from eval.golden_tests.indexer_fused.conftest import _FabricMeshCache
from eval.golden_tests.indexer_fused.helpers import IndexerCase
from ttnn.operations.indexer_fused import indexer_fused

cache = _FabricMeshCache()
mesh = cache.get()
axes = dict(
    dtype=ttnn.bfloat16,
    weight_dtype=ttnn.bfloat8_b,
    layout=ttnn.TILE_LAYOUT,
    variant="nope",
    sp_axis=0,
    topology=ttnn.Topology.Linear,
    num_links=1,
)
inp = ((1, 1, 128, 1792), (1536, 4096))
c = IndexerCase(inp, mesh_device=mesh, extras=None, op=indexer_fused, fp32_dest_acc_en=False, **axes)
c.load_chunk(0)
c.call()
ttnn.synchronize_device(mesh)
del c
mesh.disable_and_clear_program_cache()
ttnn.graph._cpp_begin_graph_capture(ttnn.graph.RunMode.NORMAL)
c = IndexerCase(inp, mesh_device=mesh, extras=None, op=indexer_fused, fp32_dest_acc_en=True, **axes)
for ch in range(3):
    c.load_chunk(ch)
    out = c.call()
trace = ttnn.graph._cpp_end_graph_capture()
usage = ttnn.graph.extract_resource_usage_per_core(trace)
print("PEAK", int(usage.peak_total))
for i, n in enumerate(trace):
    t = n.get("node_type")
    if "buffer" in t or "circular" in t:
        p = n.get("params", {})
        if t != "circular_buffer_deallocate_all" and str(p.get("buffer_type")) != "0":
            print(i, t, {k: p[k] for k in list(p)[:9]})
        if t == "circular_buffer_allocate" and i < 400 and p.get("device_id") == "0":
            pass
cache.close()
