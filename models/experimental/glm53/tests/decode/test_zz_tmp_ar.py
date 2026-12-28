import pytest, torch, ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import TPContext


@pytest.mark.parametrize("T", [2, 8])
def test_ar(column, T):
    ctx = TPContext(column)
    dev = ctx.device
    D = 6144
    grid = ttnn.num_cores_to_corerangeset(64, dev.compute_with_storage_grid_size(), row_wise=True)
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (T, D // 64), ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch.manual_seed(0)
    parts = torch.randn(ctx.tp, 1, T, D).to(torch.bfloat16)
    x = ttnn.from_torch(
        parts,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([T, 32]),
        device=dev,
        memory_config=mem,
        mesh_mapper=ctx.shard(0),
    )
    want = parts.float().sum(0)
    for links in (1, 2, 3, 4):
        for pkt in (None, 1024, 2048, 3072, 4096):
            f = lambda: ttnn.experimental.deepseek.width_sharded_all_reduce(
                x, cluster_axis=ctx.axis, num_links=links, topology=ttnn.Topology.Linear, max_packet_bytes=pkt
            )
            try:
                y = f()
                got = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(y)]
                err = max((g[0] - want).abs().max().item() for g in got)
                same = all(torch.equal(g, got[0]) for g in got)
                print(
                    f"PROF T={T} links={links} pkt={pkt}: {traced_us(dev, f):.1f} us maxerr {err:.4f} same {same}",
                    flush=True,
                )
            except Exception as e:
                print(f"PROF T={T} links={links} pkt={pkt}: FAILED {str(e)[:200]!r}", flush=True)
