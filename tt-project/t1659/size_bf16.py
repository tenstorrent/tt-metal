"""Size a native bf16 forward on CPU against fp32: the ops a transformer block spends its time in, at a small size.
Prints seconds per op in fp32 and in bf16 and the ratio. 4 threads, about a minute. No model, no clip."""
import time, torch, torch.nn.functional as F
torch.set_num_threads(4)
torch.manual_seed(0)
print("torch", torch.__version__, "mkldnn", torch.backends.mkldnn.is_available(), "threads", torch.get_num_threads())
def t(f, n=2):
    f(); best = 1e9
    for _ in range(n):
        t0 = time.time(); f(); best = min(best, time.time() - t0)
    return best
L, D, HD = 6144, 4096, 128
x = torch.randn(1, L, D); q = torch.randn(1, 2, L, HD); k = torch.randn(1, 2, L, HD); v = torch.randn(1, 2, L, HD)
lin = torch.nn.Linear(D, D); ln = torch.nn.LayerNorm(D)
ops = {
    "sdpa 2 heads %dx%d" % (L, L): lambda d: (lambda: F.scaled_dot_product_attention(q.to(d), k.to(d), v.to(d))),
    "linear %d rows" % L: lambda d: (lambda m=torch.nn.Linear(D, D).to(d), y=x.to(d): m(y)),
    "layer_norm": lambda d: (lambda m=torch.nn.LayerNorm(D).to(d), y=x.to(d): m(y)),
    "rms (pow mean rsqrt mul)": lambda d: (lambda y=x.to(d): y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)),
    "gelu tanh": lambda d: (lambda y=x.to(d): F.gelu(y, approximate="tanh")),
    "add+mul": lambda d: (lambda y=x.to(d): y + y * 0.5),
    "softmax %dx%d" % (L, L): lambda d: (lambda y=torch.randn(2, L, L).to(d): y.softmax(-1)),
    "matmul qk": lambda d: (lambda a=q.to(d), b=k.to(d).transpose(-1, -2): a @ b),
}
with torch.no_grad():
    for name, mk in ops.items():
        try:
            a = t(mk(torch.float32)); b = t(mk(torch.bfloat16))
            print("%-28s fp32 %.3fs  bf16 %.3fs  ratio %.1f" % (name, a, b, b / a), flush=True)
        except Exception as e:
            print("%-28s failed: %s" % (name, str(e)[:120]), flush=True)
    r32 = F.scaled_dot_product_attention(q, k, v)
    r16 = F.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16()).float()
    a, b = r32.flatten() - r32.mean(), r16.flatten() - r16.mean()
    print("sdpa bf16 against fp32 on noise: PCC %.6f" % float((a * b).sum() / (a.norm() * b.norm())))
