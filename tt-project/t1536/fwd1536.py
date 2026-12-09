# task 1536: per forward, how far the bf16 run's input x and output v are from the float32 reference's (relative L2, in %)
import sys, torch
a, b = sys.argv[1], sys.argv[2]
rel = lambda p, q: (100 * (p.float() - q.float()).norm() / q.float().norm()).item()
for i in range(6):
    A = torch.load(f"{a}/forward{i:02d}.pt", map_location="cpu", weights_only=False)
    B = torch.load(f"{b}/forward{i:02d}.pt", map_location="cpu", weights_only=False)
    print(f"FWD forward {i + 1}: input x {rel(A['x'], B['x']):.2f} % | velocity v {rel(A['v'], B['v']):.2f} % | audio va {rel(A['va'], B['va']):.2f} %")
A = torch.load(f"{a}/final-latents.pt", map_location="cpu", weights_only=False)
B = torch.load(f"{b}/final-latents.pt", map_location="cpu", weights_only=False)
A = A if torch.is_tensor(A) else next(v for v in A.values() if torch.is_tensor(v))
B = B if torch.is_tensor(B) else next(v for v in B.values() if torch.is_tensor(v))
print(f"FWD final video latents {tuple(A.shape)}: {rel(A, B):.2f} %")
