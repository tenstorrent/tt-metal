"""Task 1663: encoder output, second read: big-norm rows, the rows past the reference's length, per-segment rows."""
import sys

import torch

sys.argv = [sys.argv[0]] + sys.argv[1:]
import importlib.util

spec = importlib.util.spec_from_file_location("e", __file__.replace("enc1663b.py", "enc1663.py"))
src = open(__file__.replace("enc1663b.py", "enc1663.py")).read().split("\nO, R = sys.argv")[0]
exec(src)
O, R = sys.argv[1], sys.argv[2]
o, r = load(O + "/text-state.pt"), load(R + "/text-state.pt")
r = r.get("values", r)
oe = o["prompt_embeds"].float().reshape(-1, 5120)
re_ = r["prompt_embeds"].float().reshape(-1, 5120)
rt = r["text_token_tags"].reshape(-1)
n = re_.shape[0]
on, rn = oe.norm(dim=-1), re_.norm(dim=-1)
p = pcc(oe[:n], re_)
d = (oe[:n] - re_).norm(dim=-1)
top = torch.argsort(rn, descending=True)[:12]
print("reference rows with the largest norm:", [(int(i), int(rt[i]), round(float(rn[i]), 1), round(float(on[i]), 1), round(float(p[i]), 4)) for i in top], "(row, tag, ref norm, our norm, PCC)")
top = torch.argsort(on, descending=True)[:12]
print("our rows with the largest norm:", [(int(i), round(float(on[i]), 1)) for i in top])
top = torch.argsort(d, descending=True)[:12]
print("rows with the largest difference norm:", [(int(i), int(rt[i]), round(float(d[i]), 1), round(float(rn[i]), 1), round(float(on[i]), 1), round(float(p[i]), 4)) for i in top], "(row, tag, diff norm, ref norm, our norm, PCC)")
for name, a, b in (("text head 0-5", 0, 6), ("picture 1 rows 6-1015", 6, 1016), ("mid tags 1016-1021", 1016, 1022), ("picture 2 rows 1022-2031", 1022, 2032), ("text 2032-2287", 2032, 2288)):
    x, y = oe[a:b], re_[a:b]
    pp = p[a:b]
    pool = float(pcc(x.reshape(1, -1), y.reshape(1, -1)))
    print(f"{name}: rows {b - a}, pooled PCC {pool:.4f}, relative rms {float((x - y).norm() / y.norm()):.4f}, per-row PCC min {float(pp.min()):.4f} p10 {float(pp.quantile(0.1)):.4f} median {float(pp.median()):.4f}, rows < 0.98: {int((pp < 0.98).sum())}, < 0.9: {int((pp < 0.9).sum())}, ref rms {float(y.pow(2).mean().sqrt()):.3f}, our rms {float(x.pow(2).mean().sqrt()):.3f}")
# pooled without the biggest rows
m = (rt == 0)
x, y = oe[:n][m], re_[m]
print("tag-0 rows pooled PCC", float(pcc(x.reshape(1, -1), y.reshape(1, -1))), "; with rows of ref norm > 1000 left out:", end=" ")
k = rn[m] < 1000
print(float(pcc(x[k].reshape(1, -1), y[k].reshape(1, -1))), "rows left out", int((~k).sum()), "rel rms", float((x[k] - y[k]).norm() / y[k].norm()))
# the rows past 2288 in ours
ex = oe[n:]
print("our rows 2288-4095: rms", float(ex.pow(2).mean().sqrt()), "norm min/median/max", float(on[n:].min()), float(on[n:].median()), float(on[n:].max()))
c = pcc(ex[:8].unsqueeze(1), oe[:n].unsqueeze(0))  # 8 x n
print("best match of our rows 2288-2295 among our rows 0-2287:", [(int(c[i].argmax()), round(float(c[i].max()), 4)) for i in range(8)])
print("PCC of our row 2288+i with our row 2288 (constant padding?):", [round(float(x), 4) for x in pcc(ex[:6], ex[:1])], " with row 4095:", [round(float(x), 4) for x in pcc(ex[:6], ex[-1:])])
print("PCC of our rows 2288.. with our rows 0.. (cyclic repeat?):", [round(float(x), 4) for x in pcc(ex[:6], oe[:6])])
# picture 1 against picture 2 rows: structure inside a picture's rows (which rows are low)
low = (p < 0.9).nonzero().flatten().tolist()
print("rows < 0.9:", low[:60])
print("low rows minus 6 mod 1010 (first 40):", sorted((i - 6) % 1016 for i in low)[:40])
