import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

device = ttnn.open_device(device_id=0) if False else None
