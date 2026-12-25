import torch, ttnn
from eval.golden_tests.all_gather_rms_norm.helpers import create_ttnn_input_tensor, pytorch_all_gather_rms_norm
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm

cfg = ttnn.FabricRouterConfig()
cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
ttnn.set_fabric_config(
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    ttnn.FabricReliabilityMode.RELAXED_INIT,
    None,
    ttnn.FabricTensixConfig.DISABLED,
    ttnn.FabricUDMMode.DISABLED,
    ttnn.FabricManagerMode.DEFAULT,
    cfg,
)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
try:
    shape = (1, 1, 32, 32)
    x = torch.ones((1, 4, *shape))
    for c in range(4):
        x[0, c] *= c + 1
    x = x.to(torch.bfloat16)
    tx = create_ttnn_input_tensor(x, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    from eval.golden_tests.all_gather_rms_norm.helpers import create_ttnn_gamma

    gam = (torch.arange(128) / 64.0 + 0.5).to(torch.bfloat16)
    tg = create_ttnn_gamma(gam, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = all_gather_rms_norm(tx, cluster_axis=1, gamma=tg, epsilon=1e-6, num_links=1)
    exp = pytorch_all_gather_rms_norm(x, gam, 1, 1e-6)
    for i, d in enumerate(ttnn.get_device_tensors(out)):
        t = ttnn.to_torch(d).float()
        print(i, t[0, 0, 0, :8].tolist(), t[0, 0, 5, :8].tolist(), exp[0, i, 0, 0, 0, :8].tolist())
        print(
            i,
            "got row0 per slice:",
            [t[0, 0, 0, 32 * q].item() for q in range(4)],
            "exp",
            [exp[0, i, 0, 0, 0, 32 * q].item() for q in range(4)],
        )
finally:
    ttnn.close_mesh_device(mesh)
