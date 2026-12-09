#!/usr/bin/env python3
"""Task 1638: the fp32 arm's per-op replay beside the base arm's (task 1623).
mktable1638.py <dir with the fp32 arm's ops-bNN.json> <dir with the base arm's ops-bNN.json> > ops-table-fp32.md"""
import json
import sys

F, B = sys.argv[1], sys.argv[2]
OWN = ["a n1", "b q", "b k", "b v", "c qn", "c kn", "d att", "e out", "e gate"]
print("# Task 1638: per-op replay of the attention half with the fp32 attention arm on, beside the base arm")
print()
print("Forward 0, seed 42, HyperFlow Flash, 4 s hedgehog start-picture request, 107 frames, 1344x768. Device dumps on the")
print("project host's galaxy (blx04): fp32 arm job 462 (arm O with T1608_SDPA_FP32=1: fp32_dest_acc_en on the ring SDPA,")
print("(q, k) chunks 128x512), base arm job 437 (task 1623). CPU replay with the authors' code in float32 and bf16 on the")
print("device's own inputs, on f201's host CPUs; every 8th packed row (4362 of 34892: 4158 video, 45 audio, 159 text).")
print("'own' = error at the op's own output, % of the float32 op on the same input. 'adds' = what the op adds at the")
print("attention half's output, % of the float32 half on the device's x.")
for b in ("00", "24"):
    f = json.load(open(f"{F}/ops-b{b}.json"))
    o = json.load(open(f"{B}/ops-b{b}.json"))
    print()
    print(f"## Device block {f['block']} (authors' block {f['authors_block']})")
    print()
    print("### Error at each op's own output, %")
    print()
    print("| op output | device, base arm | device, fp32 arm | authors' bf16 (base arm's inputs) | authors' bf16 (fp32 arm's inputs) |")
    print("|---|---|---|---|---|")
    for k in OWN:
        row = [o["local_pct"].get(k + " device"), f["local_pct"].get(k + " device"), o["local_pct"].get(k + " bf16"), f["local_pct"].get(k + " bf16")]
        print(f"| {k} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in row) + " |")
    for g in ("video", "audio", "text", "all"):
        fg, og = f["groups"][g], o["groups"][g]
        print()
        print(f"### {g} rows ({fg['rows']}): the half on the device {og['half_dev_pct']:.3f} % (base arm) and {fg['half_dev_pct']:.3f} % (fp32 arm); "
              f"in the authors' bf16 {og['half_bf16_pct']:.3f} % and {fg['half_bf16_pct']:.3f} %")
        print()
        print("| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | "
              "fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |")
        print("|---|---|---|---|---|---|---|")
        for fo, oo in zip(fg["ops"], og["ops"]):
            assert fo["op"] == oo["op"]
            print(f"| {fo['op']} | {oo['dev_pct']:.3f} | {fo['dev_pct']:.3f} | {fo['bf16_pct']:.3f} | {fo['ratio']:.2f} | "
                  f"{100 * fo['share_of_dev_sq']:.1f} % | {100 * fo['share_of_extra_sq']:.1f} % |")
    print()
    print(f"q, k channel layout mapping used: {f['layout']} (fit % " + ", ".join(f"{k}: {v:.3f}" for k, v in f["layout_fit"].items()) + ")")
