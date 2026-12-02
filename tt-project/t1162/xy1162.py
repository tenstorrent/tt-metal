import sys, torch
O = sys.argv[1]
def load(a):
    return torch.load(f"{O}/v1t.rb-c4r-r-f8-{a}-s42.fwd.pt", map_location="cpu", weights_only=True)
x, y = load("x"), load("y")
def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))
for s in ("video", "audio"):
    for fx, fy in zip(x[s], y[s]):
        cx = fx["sample"].double() + fx["sigma"] * fx["model_output"].double()
        cy = fy["sample"].double() + fy["sigma"] * fy["model_output"].double()
        rel = float((cx - cy).norm() / cy.norm())
        print(f"{s} forward {int(fx['i'])+1} sigma {float(fx['sigma']):.6f}: input PCC {pcc(fx['sample'], fy['sample']):.5f}  clean x against y PCC {pcc(cx, cy):.5f}  rel err {rel:.4f}  velocity PCC {pcc(fx['model_output'], fy['model_output']):.5f}")
