import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn

m = du.mesh()
du.exact(m, (1, 1, 640, 1792), (1792, 5632))
du.close()
