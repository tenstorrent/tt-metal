import torch, ttnn

device = ttnn.open_device(device_id=0)
for S in (4736, 2368):
    i = ttnn.from_torch(torch.randint(0, 4096, (1, S)), dtype=ttnn.uint32, device=device)
    print("CASE", S, list(ttnn.TensorAccessorArgs(i).get_compile_time_args()), i.buffer_aligned_page_size())
ttnn.close_device(device)
