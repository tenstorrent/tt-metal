import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn

m = du.mesh()
du.run(m, (1, 1, 32, 32), (32, 128), num_links=1, weight_dtype=ttnn.bfloat16)
du.close()
