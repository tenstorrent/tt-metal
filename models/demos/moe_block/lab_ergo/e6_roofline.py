"""Per-op speed of light of the MoE block on a stage (each op at 100% of the resource that binds it: TP / SP links,
Tensix math, DRAM), for the 50%-of-roofline goal. python3 e6_roofline.py [stage] [chunks].
Ops as the block runs them: head (x all-gather over TP, router, shared expert, its reduce-scatter), dispatch, routed
experts + combine (one program), tail (TP all-to-all, + shared add). Uses roofline.py's hardware, link and sim model."""
import sys

import roofline as R

ERGO64 = dict(E=64, K=8, H=8192, I=4096, Is=8192, gated=False)
GLM64 = dict(E=64, K=8, H=6144, I=2048, Is=2048, gated=True)


def sol(p, stage, T, dram_gbs=512, fid_se="HiFi2", fid_router="HiFi3", wire_bytes_per_value=2.0, presum=False):
    SP, TP, wsp, wtp = R.STAGES[stage]
    N, H, I, Is, E, K = SP * TP, p["H"], p["I"], p["Is"], p["E"], p["K"]
    q, o, epc = T / SP, T / N, E / N
    dram = dram_gbs * 1e3
    nmat = 3 if p["gated"] else 2
    se_up = (2 if p["gated"] else 1)
    # head: links (x AG + shared RS, both on the TP links), math (router + shared expert), DRAM (their weights)
    links = R.link_us(R.ag_load(TP, wtp), q * (H / TP) * 2) * 2
    math = R.math_us(2 * q * H * (se_up * Is / TP) + 2 * q * (Is / TP) * H, fid_se) + R.math_us(
        2 * q * (H / TP) * E, fid_router)
    w = (se_up * H * Is / TP + Is / TP * H) * R.BPE["bf8"] + (H / TP) * E * 2
    head = max(links, math, w / dram)
    # dispatch / combine: busiest-link rows (Monte Carlo, uniform routing)
    L = R.loads(stage, p, T, presum)
    row = H * 2
    disp = max(R.link_us(L["dX"], row * R.PLANES), R.link_us(L["dY"], row * R.PLANES))
    comb = max(R.link_us(L["cX"], H * wire_bytes_per_value * R.PLANES), R.link_us(L["cY"], H * wire_bytes_per_value * R.PLANES))
    rows = T * K / N
    e_dram = (epc * nmat * H * I * R.BPE["bf4"] + 2 * rows * H * 2) / dram
    e_math = R.math_us(2 * nmat * rows * H * I)
    exp = max(e_dram, e_math, comb)
    tail = R.link_us(R.a2a_load(TP, wtp), o * (H / TP) * 2)  # (each chip sends each other its H / TP column block)
    return dict(head=head, dispatch=disp, experts_combine=exp, tail=tail,
                parts=dict(head_links=links, head_math=math, e_dram=e_dram, e_math=e_math, comb=comb))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "1x4"
    chunks = [int(c) for c in (sys.argv[2] if len(sys.argv) > 2 else "640,1280,2560,5120").split(",")]
    for name, p in (("Ergo-64", ERGO64), ("GLM-5.3-64", GLM64)):
        for T in chunks:
            r = sol(p, stage, T)
            pp = r["parts"]
            print(f"{name:11} {stage} T {T:5}: head {r['head']:7.1f} | dispatch {r['dispatch']:6.1f} | experts+combine "
                  f"{r['experts_combine']:7.1f} (dram {pp['e_dram']:.0f} math {pp['e_math']:.0f} comb {pp['comb']:.0f}) | "
                  f"tail {r['tail']:6.1f} us   [head links {pp['head_links']:.0f} math {pp['head_math']:.0f}]")
