import torch, ttnn

device = ttnn.open_device(device_id=0, l1_small_size=16384)
torch.manual_seed(0)
x = torch.randn(1, 8, 8, 32)
w = torch.randn(32, 32, 3, 3)
ref = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), w, padding=1).permute(0, 2, 3, 1)
names = [
    "RELU6",
    "LEAKY_RELU",
    "HARDSIGMOID",
    "HARDSWISH",
    "HARDTANH",
    "MISH",
    "EXP",
    "LOG",
    "ABS",
    "SOFTPLUS",
    "SELU",
    "ELU",
    "SIGN",
    "SQUARE",
    "RECIP",
    "RSQRT",
    "NEG",
    "GELU_TANH",
]
for n in names:
    if not hasattr(ttnn.UnaryOpType, n):
        print("ACT", n, "no enum")
        continue
    try:
        cc = ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, n)))
        o = ttnn.conv2d(
            input_tensor=ttnn.from_torch(x, ttnn.bfloat16, device=device),
            weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
            device=device,
            in_channels=32,
            out_channels=32,
            batch_size=1,
            input_height=8,
            input_width=8,
            kernel_size=(3, 3),
            padding=(1, 1),
            conv_config=cc,
        )
        g = ttnn.to_torch(o).float().reshape(1, 8, 8, 32)
        print("ACT", n, "accepted", g.flatten()[:4].tolist(), ref.flatten()[:4].tolist())
    except Exception as e:
        print("ACT", n, "refused", str(e).splitlines()[0][:150])
ttnn.close_device(device)
