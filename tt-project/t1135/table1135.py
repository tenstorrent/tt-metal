"""Task 1135: the adapter-merge table from merge1135.py's rows.

  table1135.py <data dir> <out dir>

Reads measure-<kind>.jsonl, hash-<kind>.jsonl and cache-<kind>.json (each optional) from the data dir and
writes TABLE.txt and layers-<kind>.tsv to the out dir. Sums over layers are rebuilt from each row's ratios
and norms, so the overall rows are true whole-model figures, not averages of per-layer ratios.
"""
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["TZ"] = "America/Los_Angeles"  # the project's home zone, whatever the host runs in
time.tzset()
data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
KINDS = (("hyperflow", "HyperFlow 8-step v1.0"), ("lightx2v", "LightX2V fl2v 4-step v1.3"))
NAMES = (("ours", "ours: random rounding, seed 0"), ("rtn", "nearest rounding of the exact sum"))


def load(kind):
    path = data_dir / f"measure-{kind}.jsonl"
    if not path.exists():
        return None
    rows, host, summary = [], [], {}
    for line in open(path):
        row = json.loads(line)
        if "key" in row:
            rows.append(row)
        elif "host_key" in row:
            host.append(row)
        elif row.get("summary"):
            summary = row
    second = None
    path = data_dir / f"hash-{kind}.jsonl"
    if path.exists():
        second = {row["key"]: row["sha"] for row in map(json.loads, open(path)) if "key" in row}
    cache = [json.load(open(path)) for path in sorted(data_dir.glob(f"cache-{kind}*.json"))]  # one per cache checked
    return {"rows": rows, "host": host, "summary": summary, "second": second, "cache": cache}


def sums(rows, name):
    total = dict(n=0, dd=0.0, bb=0.0, ss=0.0, cc=0.0, cd=0.0, ee=0.0, xx=0.0, inside=0.0)
    for row in rows:
        n = row["shape"][0] * row["shape"][1]
        dd = row["fro_delta"] ** 2
        part = row[name]
        ee = part["err_over_delta"] ** 2 * dd
        total["n"] += n
        total["dd"] += dd
        total["bb"] += row["rms_base"] ** 2 * n
        total["ss"] += row["rms_step"] ** 2 * n
        total["cc"] += part["norm_ratio"] ** 2 * dd
        total["cd"] += part["share"] * dd
        total["ee"] += ee
        total["xx"] += ee / part["err_over_weight"] ** 2
        total["inside"] += (part["err_inside_over_delta"] ** 2) * dd
    return total


def overall(rows, name):
    t = sums(rows, name)
    return {
        "share": t["cd"] / t["dd"],
        "cos": t["cd"] / math.sqrt(t["cc"] * t["dd"]),
        "norm_ratio": math.sqrt(t["cc"] / t["dd"]),
        "err_over_delta": math.sqrt(t["ee"] / t["dd"]),
        "err_over_weight": math.sqrt(t["ee"] / t["xx"]),
        "err_over_quantum": math.sqrt(t["ee"] / t["n"]) / (math.sqrt(t["ss"] / t["n"]) / math.sqrt(12.0)),
        "err_inside_over_delta": math.sqrt(t["inside"] / t["dd"]),
        "delta_over_weight": math.sqrt(t["dd"] / t["bb"]),
        "delta_over_step": math.sqrt(t["dd"] / t["ss"]),
    }


def spread(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{statistics.median(values):.{digits}f} [{min(values):.{digits}f} .. {max(values):.{digits}f}]"


def short(key):
    key = key.replace("token_refiner.refiner_blocks.", "refiner.").replace("transformer_blocks.", "block.")
    return key.removesuffix(".weight")


def group(key):
    parts = short(key).split(".")
    return f"{parts[0]} {'.'.join(parts[2:])}"


def rule_check(data):
    """The six lines of NOISE-LEVEL.txt, each pass, FAIL or pending, with the count behind it."""
    rows = data["rows"]
    done = bool(data["summary"])
    lines, failed = [], []
    second = data["second"]
    if second is None or not done:
        lines.append("N1 two loads bit-identical: pending (second load not finished)")
    else:
        differ = [row["key"] for row in rows if second.get(row["key"]) != row["sha"]]
        ok = not differ and len(second) == len(rows)
        lines.append(f"N1 two loads bit-identical: {'pass' if ok else 'FAIL'} ({len(rows) - len(differ)} of {len(rows)} "
                     "weights have the same sha256 in two separate processes)")
        if not ok:
            failed.append("N1")
    ours = overall(rows, "ours")
    shares = [row["ours"]["share"] for row in rows]
    outside = sum(1 for share in shares if not 0.95 <= share <= 1.05)
    ok = 0.98 <= ours["share"] <= 1.02 and not outside
    lines.append(f"N2 share of the adapter kept 0.98..1.02 overall, 0.95..1.05 a layer: {'pass' if ok else 'FAIL'} "
                 f"(overall {ours['share']:.4f}; layers {min(shares):.4f} .. {max(shares):.4f}; {outside} outside)")
    if not ok:
        failed.append("N2")
    quanta = [row["ours"]["err_over_quantum"] for row in rows]
    over = sum(1 for value in quanta if value > 1.5)
    lines.append(f"N3 error at most 1.5 x the bf16 storage error (step/sqrt 12) a layer: {'pass' if not over else 'FAIL'} "
                 f"(layers {min(quanta):.2f} .. {max(quanta):.2f}; {over} over)")
    if over:
        failed.append("N3")
    sigma = [row["ours"]["sigma1_err_over_sigma1_delta"] for row in rows]
    inside = [row["ours"]["err_inside_over_delta"] for row in rows]
    bad_sigma = sum(1 for value in sigma if value >= 0.10)
    bad_inside = sum(1 for value in inside if value >= 0.05)
    ok = not bad_sigma and not bad_inside
    lines.append(f"N4 largest singular value of the error under 10% of the adapter's, and the error inside the adapter's "
                 f"own row and column space under 5% of the adapter: {'pass' if ok else 'FAIL'} "
                 f"(singular ratio {min(sigma):.3f} .. {max(sigma):.3f}, {bad_sigma} of {len(rows)} layers at or over 0.10; "
                 f"inside {min(inside):.3f} .. {max(inside):.3f}, {bad_inside} of {len(rows)} at or over 0.05)")
    if not ok:
        failed.append("N4")
    worst = data["summary"].get("host_fp32_worst_rel_err")
    if data["host"]:
        ok = worst is not None and worst < 1e-6
        lines.append(f"N5 fp32 time embedders equal the exact sum to 1e-6: {'pass' if ok else 'FAIL'} "
                     f"(worst relative error {worst:.1e} over {len(data['host'])} tensors)")
        if not ok:
            failed.append("N5")
    else:
        lines.append("N5 fp32 time embedders: does not apply (this adapter has none)" if done else "N5: pending")
    if not data["cache"]:
        lines.append("N6 cached device tensors hold today's loader output: pending")
    for cache in data["cache"]:
        ok = cache["checked"] > 0 and cache["equal"] == cache["checked"]
        lines.append(f"N6 cached device tensors hold today's loader output: {'pass' if ok else 'FAIL'} "
                     f"({cache['equal']} of {cache['checked']} sampled files have exactly the loader's values, "
                     f"{cache['placed']} of them also checked position by position; cache {cache['cache']})")
        if not ok and "N6" not in failed:
            failed.append("N6")
    return lines, failed


def layer_lines(rows):
    head = (f"{'layer':34s} {'shape':>11s} {'d/w':>7s} {'d/step':>6s} {'<half':>5s} | "
            f"{'share':>6s} {'cos':>5s} {'norm':>5s} {'err/d':>5s} {'err/w':>7s} {'err/q':>5s} {'sing':>5s} {'in':>5s} | "
            f"{'share':>6s} {'cos':>5s} {'norm':>5s} {'err/d':>5s} {'in':>5s}")
    lines = [head]
    for row in rows:
        ours, rtn = row["ours"], row["rtn"]
        lines.append(
            f"{short(row['key']):34s} {row['shape'][0]:5d}x{row['shape'][1]:<5d} "
            f"{row['rms_delta'] / row['rms_base']:7.5f} {row['median_delta_in_steps']:6.3f} "
            f"{row['share_delta_under_half_step']:5.3f} | "
            f"{ours['share']:6.4f} {ours['cos']:5.3f} {ours['norm_ratio']:5.2f} {ours['err_over_delta']:5.2f} "
            f"{ours['err_over_weight']:7.5f} {ours['err_over_quantum']:5.2f} "
            f"{ours['sigma1_err_over_sigma1_delta']:5.3f} {ours['err_inside_over_delta']:5.3f} | "
            f"{rtn['share']:6.4f} {rtn['cos']:5.3f} {rtn['norm_ratio']:5.2f} {rtn['err_over_delta']:5.2f} "
            f"{rtn['err_inside_over_delta']:5.3f}")
    return lines


def write_tsv(kind, rows):
    fields = ["rms_base", "rms_delta", "max_abs_delta", "rms_step", "median_delta_in_steps",
              "share_delta_under_half_step", "share_delta_under_tenth_step", "fro_delta", "sigma1_delta",
              "sigma_median_delta", "effective_rank_delta", "zeros_in_base"]
    inner = list(rows[0]["ours"])
    path = out_dir / f"layers-{kind}.tsv"
    with open(str(path) + ".tmp", "w") as out:
        out.write("\t".join(["key", "rows", "cols", "rank", "scale", "sha256_ours"] + fields
                            + [f"ours_{name}" for name in inner] + [f"rtn_{name}" for name in inner]) + "\n")
        for row in rows:
            cells = [row["key"], row["shape"][0], row["shape"][1], row["rank"], row["scale"], row["sha"]]
            cells += [row[name] for name in fields]
            cells += [row["ours"][name] for name in inner] + [row["rtn"][name] for name in inner]
            out.write("\t".join("" if cell is None else str(cell) for cell in cells) + "\n")
    os.replace(str(path) + ".tmp", path)


def section(kind, title, data):
    rows = data["rows"]
    done = bool(data["summary"])
    lines = ["", "=" * 100, f"{title}: {len(rows)} bf16 weights measured" + ("" if done else " (RUN NOT FINISHED)"), "=" * 100]
    summary = data["summary"]
    if summary:
        lines.append(f"pairs in the file by the authors' key rules: {summary['official_pairs']}; merged by our loader into "
                     f"bf16 weights: {len(rows)}; kept fp32 on the host side (time embedders): {summary['host_fp32_targets']}; "
                     f"in the file but not applied by us: {len(summary['official_not_merged'])}; applied by us but not in "
                     f"the file: {len(summary['merged_not_official'])}")
    lines.append(f"scale (alpha / rank x strength 1): {rows[0]['scale']}; rank {rows[0]['rank']}")
    first = overall(rows, "ours")
    lines.append("")
    lines.append("The adapter against the base weight and its bf16 step (whole model, then median [min .. max] over layers)")
    lines.append(f"  size of the adapter change / size of the base weight (Frobenius): {first['delta_over_weight']:.6f}   "
                 + spread([row['rms_delta'] / row['rms_base'] for row in rows], 6))
    lines.append(f"  rms adapter change / rms bf16 step of the weight:                  {first['delta_over_step']:.4f}   "
                 + spread([row['rms_delta'] / row['rms_step'] for row in rows], 4))
    lines.append("  median |adapter change| in bf16 steps, per layer:                  "
                 + spread([row['median_delta_in_steps'] for row in rows], 4))
    lines.append("  share of entries whose change is under half a step, per layer:     "
                 + spread([row['share_delta_under_half_step'] for row in rows], 4))
    lines.append("  share of entries whose change is under a tenth of a step:          "
                 + spread([row['share_delta_under_tenth_step'] for row in rows], 4))
    lines.append("")
    lines.append(f"{'':58s} {'whole model':>11s}   median [min .. max] over layers")
    for name, label in NAMES:
        whole = overall(rows, name)
        lines.append(f"  {label}")
        for field, text, digits in (
                ("share", "share of the adapter kept (projection on the exact change)", 4),
                ("cos", "cosine of [merged - base] with the exact change", 3),
                ("norm_ratio", "size of [merged - base] / size of the exact change", 3),
                ("err_over_delta", "error against the exact merged weight / adapter change", 3),
                ("err_over_weight", "error against the exact merged weight / weight", 6),
                ("err_over_quantum", "error / bf16 storage error (step / sqrt 12)", 3),
                ("err_inside_over_delta", "error inside the adapter's row+column space / adapter", 3)):
            lines.append(f"    {text:56s} {whole[field]:11.{digits}f}   "
                         + spread([row[name][field] for row in rows], digits))
        lines.append(f"    {'cosine of what is seen inside that space with the adapter':56s} {'':11s}   "
                     + spread([row[name]['cos_inside'] for row in rows], 4))
        lines.append(f"    {'largest singular value inside that space / adapter':56s} {'':11s}   "
                     + spread([row[name]['sigma1_err_inside_over_sigma1_delta'] for row in rows], 3))
        if name == "ours":
            lines.append(f"    {'largest singular value of the error / of the adapter':56s} {'':11s}   "
                         + spread([row[name]['sigma1_err_over_sigma1_delta'] for row in rows], 3))
        lines.append(f"    {'share of entries that differ from the base weight':56s} {'':11s}   "
                     + spread([row[name]['changed'] for row in rows], 4))
        lines.append(f"    {'largest error in bf16 steps; mean error in steps':56s} {'':11s}   "
                     f"{max(row[name]['max_err_in_steps'] for row in rows):.3f}; "
                     + spread([row[name]['bias_in_steps'] for row in rows], 5))
        over = sum(row[name]['max_err_in_steps'] > 1 for row in rows)
        if over:
            lines.append(f"      over one step in {over} of {len(rows)} layers: single entries where the base weight and "
                         "the adapter's change cancel to almost 0. The step")
            lines.append("      is counted at the exact value, tiny there, so the last-digit error of the loader's fp32 "
                         "sum counts as many steps; its size is negligible.")
            checked = out_dir / f"MAXERR-{kind}.txt"
            if checked.exists():
                lines += [f"      {text}" for text in checked.read_text().rstrip().splitlines()]
    if data["host"]:
        lines.append("")
        lines.append("  the two time embedders (fp32 on the device, fused in fp32 by _fused_time_embedder_states):")
        for row in data["host"]:
            extra = f", error / adapter change {row['err_over_delta']:.1e}, adapter change / weight {row['delta_over_weight']:.4f}" \
                if "err_over_delta" in row else ""
            lines.append(f"    {row['host_key']:44s} {row['ours_dtype']:14s} relative error {row['rel_err']:.1e}{extra}")
    checks, failed = rule_check(data)
    lines.append("")
    lines.append("  The noise-level rule (NOISE-LEVEL.txt, written before any number):")
    lines += [f"    {line}" for line in checks]
    lines.append(f"    -> {'above noise level: ' + ', '.join(failed) + ' fail' if failed else 'no line fails so far'}")
    lines.append("")
    lines.append("  By layer kind: median [min .. max] over the layers of that kind (ours | nearest rounding)")
    lines.append(f"    {'kind':26s} {'n':>3s}  {'d/step median':24s} {'ours err/d':22s} {'ours sing':24s} {'ours inside':24s} {'nearest share':24s}")
    kinds = {}
    for row in rows:
        kinds.setdefault(group(row["key"]), []).append(row)
    for name, members in sorted(kinds.items()):
        lines.append(f"    {name:26s} {len(members):3d}  "
                     f"{spread([row['median_delta_in_steps'] for row in members]):24s} "
                     f"{spread([row['ours']['err_over_delta'] for row in members], 2):22s} "
                     f"{spread([row['ours']['sigma1_err_over_sigma1_delta'] for row in members]):24s} "
                     f"{spread([row['ours']['err_inside_over_delta'] for row in members]):24s} "
                     f"{spread([row['rtn']['share'] for row in members]):24s}")
    return lines, failed, done


def main():
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M %Z", time.localtime())
    body, per_layer, reading = [], [], []
    for kind, title in KINDS:
        data = load(kind)
        if data is None or not data["rows"]:
            body += ["", f"{title}: not measured yet"]
            reading.append(f"{title}: not measured yet")
            continue
        lines, failed, done = section(kind, title, data)
        body += lines
        write_tsv(kind, data["rows"])
        per_layer += ["", f"{title}: every layer (file layers-{kind}.tsv has all columns)",
                      "  left of the first bar: the adapter (d = adapter change, w = base weight, step = bf16 step, <half = share of "
                      "entries under half a step);",
                      "  middle: ours; right: nearest rounding of the exact sum. sing = largest singular value of the error / of "
                      "the adapter; in = error inside the adapter's row+column space / adapter"]
        per_layer += layer_lines(data["rows"])
        ours, rtn = overall(data["rows"], "ours"), overall(data["rows"], "rtn")
        reading.append(
            f"{title}{'' if done else ' (partial)'}: our merge keeps {ours['share'] * 100:.2f}% of the adapter on average "
            f"but adds rounding noise {ours['err_over_delta']:.1f}x the adapter's own size to every weight "
            f"(cosine {ours['cos']:.2f}, {ours['err_over_weight'] * 100:.3f}% of the weight, "
            f"{ours['err_over_quantum']:.2f}x the error any fp32 weight takes when stored as bf16); "
            f"nearest rounding would keep {rtn['share'] * 100:.0f}% of it. Rule lines failing: {', '.join(failed) or 'none'}.")
    extra = out_dir / "READING.txt"
    head = [
        "Adapter merge on base H3 (MiniMax-H3): what our loader hands to the device against the exact fp32 sum",
        f"task 1135; written {stamp}; numbers from tt-project/t1135/merge1135.py (CPU only, no device, no render)",
        "",
        "READING",
    ]
    head += [f"  {line}" for line in reading]
    if extra.exists():
        head += ["", *[f"  {line}" for line in extra.read_text().rstrip().splitlines()]]
    head += [
        "  No number here is a verdict on how a clip looks.",
        "",
        "HOW EACH SIDE APPLIES THE ADAPTER",
        "  exact (this table's yardstick): W + scale x (B @ A), W the bf16 base weight read as is, summed in float64 and",
        "    never rounded; scale = alpha / rank x strength 1.",
        "  HyperFlow authors (Video-Rebirth/hyperflow 1dd2f342aba5, src/hyperflow_h3/lora.py): the adapter stays a side",
        "    branch on unchanged bf16 weights, y = W x + B(A x): LoraConfig(r=rank, lora_alpha=metadata.lora_alpha) and",
        "    transformer.add_adapter (lines 326-334), keys transformer.<module>.lora_A.weight / lora_B.weight (170-194),",
        "    rank check (319-324), tensors copied in the parameter's dtype (362-365). lora_alpha 256 / rank 256 = 1.0.",
        "    Nothing is merged into a weight, so no weight is rounded.",
        "  LightX2V authors (ModelTC/LightX2V 0e5e721e1242, lightx2v/models/networks/minimax_h3/lora.py): merge_lora_weight",
        "    (lines 60-70): delta = torch.mm(up, down); merged.add_(delta, alpha = alpha / rank x strength) (69);",
        "    parameter.copy_(merged) (70), which rounds to the nearest bf16 (docstring: 'including the final BF16 rounding').",
        "    Key suffixes .lora_A.default.weight / .lora_B.default.weight (20-21); alpha from the tensor, else the file's",
        "    metadata, else the config (27-40): here metadata alpha 8 / rank 128 = 0.0625.",
        "    The Turbo script (ModelTC/Minimax-H3-Turbo 02e26d591f7a, inference_minimax_h3.py): load_lora_adapter (713-765)",
        "    and set_adapters('default', weights=lora_scale) (765) keep a side branch; --fuse-lora (766-774) merges.",
        "  ours (ltx-rt, models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py _read_safetensors, lines 191-215):",
        "    for each target in sorted key order, weight.float() + scale x (B.float() @ A.float()) in fp32, then",
        "    _round_bf16_stochastic with one torch.Generator seeded 0: each value goes up or down to a bf16 neighbour with",
        "    the odds that make the average exact. HyperFlow's two time embedders stay fp32 and are summed in fp32.",
        "  tt-metal main (ef845e9eb28a): the same _round_bf16_stochastic and seed 0 since commit 15d5b0028220 (11-02):",
        "    main merges the same way.",
        "",
        "WHAT THE COLUMNS MEAN",
        "  share: projection of [merged - base] on the exact adapter change, 1 = all of it is there on average.",
        "  cosine, size ratio: [merged - base] against the exact change. Both are low by construction whenever the change is",
        "    smaller than a bf16 step (rounding noise is then larger than the change), so the rule does not use them.",
        "  error: merged weight minus exact merged weight. 'error / bf16 storage error' compares it with step / sqrt 12, the",
        "    error any fp32 weight takes when stored to the nearest bf16; random rounding gives up to step / sqrt 6.",
        "  inside the adapter's space: the error projected on the adapter's own output and input directions (the rank-r",
        "    column space of B and row space of A), against the adapter's size there.",
    ]
    text = "\n".join(head + body + [""] + per_layer) + "\n"
    path = out_dir / "TABLE.txt"
    with open(str(path) + ".tmp", "w") as out:
        out.write(text)
    os.replace(str(path) + ".tmp", path)
    print("wrote", path, len(text.splitlines()), "lines")


main()
