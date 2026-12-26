import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn, torch
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import pytorch_matmul_reduce_scatter

m = du.mesh((4, 1))
for a_shape, w_shape, sd, adt, wdt in [
    ((1, 1, 640, 2048), (2048, 7168), -1, ttnn.bfloat8_b, ttnn.bfloat4_b),
    ((1, 1, 640, 1536), (1536, 2048), -2, ttnn.bfloat16, ttnn.bfloat4_b),
    ((640, 2048), (2048, 7168), -2, ttnn.bfloat8_b, ttnn.bfloat8_b),
]:
    torch.manual_seed(0)
    a = quantize_like_device(torch.randn((4, 1, *a_shape)).to(torch.bfloat16), adt)
    w = quantize_like_device((torch.randn((4, 1, *w_shape)) * w_shape[0] ** -0.5).to(torch.bfloat16), wdt)
    ta = create_ttnn_input_tensor(a, m, dtype=adt, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, m, dtype=wdt, layout=ttnn.TILE_LAYOUT)
    out = du.per_device(matmul_reduce_scatter(ta, tw, cluster_axis=0, scatter_dim=sd, num_links=2))
    exp = pytorch_matmul_reduce_scatter(a, w, 0, sd).float()
    for i, g in enumerate(out):
        print(a_shape, adt, wdt, "device", i, "pcc/rms", du.pcc_rms(g, exp[i, 0]))
du.close()
