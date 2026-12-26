import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn

m = du.mesh((4, 1))
du.run(m, (1, 1, 640, 1536), (1536, 2048), cluster_axis=0, scatter_dim=-1, num_links=2)
du.close()
