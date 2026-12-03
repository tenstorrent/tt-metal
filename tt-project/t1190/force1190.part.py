def force_passes(args, kwargs):
    """t1190: forward 1 with the device's rows forced in and the device's time embedding (--left-temb) given to every
    block. left.json holds the comparisons (rel: rms of the difference over the rms of the fp32 value; gain: the
    compared value projected on the fp32 one). Every block is given the device's input rows of that block. Per block:
      own.D       the device's output against this code's fp32 block, of the block's change of the rows
      own.A       this code's block in bf16 (a deep copy cast to bfloat16, given the same rows and the same fp32 time
                  embedding and RoPE table, as the authors' bf16 pipeline keeps them) against the fp32 block
      own.floor   the fp32 output rounded to bf16, against itself
      own.direct  the device's output against the bf16 block's
    and for the blocks with stage dumps the same four per op (stages), each op given the device's rows before it:
    norm1 and norm2 on the norm's output after the AdaLN scale and shift, attention and ff on the update they add
    (gate included). check: blocks of --left-check with this code's own time embedding, as task 1161 measured them.
    --left-keep: tabNN.pt (the AdaLN tables: fp32 and bf16 with the device's time embedding, fp32 with this code's)
    and bNN.ops.pt (norm outputs before the scale and shift, attention and ff outputs before the gate, both arms).
    The last block's output is replaced by the device's, as in task 1161's script; forward00.pt is not a result of
    this task."""
    src = Path(a.force)
    blocks = transformer.transformer_blocks
    nb, n = len(blocks), kwargs["position_ids"].shape[0]
    kinds = ("video", "audio", "text")
    bf16 = torch.bfloat16
    tag = torch.empty(n, dtype=torch.long)
    for i, kind in enumerate(kinds):
        tag[kwargs[f"{kind}_indices"]] = i
    keepdir = Path(a.left_keep) if a.left_keep else None
    if keepdir is not None:
        keepdir.mkdir(parents=True, exist_ok=True)
    check = {int(v) for v in a.left_check.split(",") if v != ""}
    temb_dev = torch.load(a.left_temb, weights_only=True)["linear_2"].reshape(1, -1).float()
    flags = set()
    for line in open("/proc/cpuinfo"):
        if line.startswith("flags"):
            flags = {f for f in line.split() if "bf16" in f}
            break
    report = {"dumps": str(src), "rows": n, "left_temb": a.left_temb, "cpu_bf16_flags": sorted(flags),
              "rows_per_kind": {kind: int((tag == i).sum()) for i, kind in enumerate(kinds)},
              "blocks": [], "stages": {}, "check": {}}

    def dev(name):
        return torch.load(src / f"{name}.pt", weights_only=True)

    def cmp(x, ref, base=None):
        row = {}
        for i, kind in enumerate(kinds):
            m = tag == i
            d, r = x[m].double(), ref[m].double()
            if base is not None:
                d, r = d - base[m].double(), r - base[m].double()
            row[kind] = {"rel": float((d - r).norm() / r.norm()), "gain": float((d * r).sum() / (r * r).sum()),
                         "pcc": float(torch.corrcoef(torch.stack([d.flatten(), r.flatten()]))[0, 1]),
                         "rms": float(r.pow(2).mean().sqrt())}
        return row

    def quad(v_dev, v16, v32, base=None):
        return {"D": cmp(v_dev, v32, base), "A": cmp(v16, v32, base), "floor": cmp(v32.to(bf16).float(), v32, base),
                "direct": cmp(v_dev, v16, base)}

    def rel(x, ref):
        x, ref = x.double(), ref.double()
        return float((x - ref).norm() / ref.norm())

    def exact(v):
        return bool(torch.equal(v.to(bf16).float(), v.float()))

    def save():
        (out / "left.json.tmp").write_text(json.dumps(report, indent=1) + "\n")
        (out / "left.json.tmp").rename(out / "left.json")

    full = dev("in.all")
    assert full.ndim == 2 and full.shape[0] >= n, f"in.all {tuple(full.shape)}"
    report["padding_absmax"] = float(full[n:].float().abs().max()) if full.shape[0] > n else None
    cur = {}
    names = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")

    def a_pre(k):
        def hook(module, hargs):
            assert len(hargs) == 4, f"block called with {len(hargs)} positional arguments"
            x = (full[:n] if k == 0 else dev(f"b{k - 1:02d}")).to(hargs[0].dtype)
            temb = temb_dev.to(hargs[1].dtype)
            if k == 0:
                report["input"] = cmp(x, hargs[0][0])
                say(f"left: the device's block 0 input against this code's: {report['input']}")
                bad = [kind for kind in kinds if report["input"][kind]["pcc"] < 0.9]
                if bad:
                    save()
                    raise SystemExit(f"left: the device's {bad} rows do not line up with this code's packed order")
                assert tuple(hargs[1].shape) == tuple(temb.shape), f"temb {tuple(hargs[1].shape)} {tuple(temb.shape)}"
                ta, td = hargs[1].double(), temb.double()
                report["temb"] = {"rel": rel(td, ta), "gain": float((td * ta).sum() / (ta * ta).sum()),
                                  "rms_dev": float(td.pow(2).mean().sqrt()), "rms_auth": float(ta.pow(2).mean().sqrt()),
                                  "dtype_auth": str(hargs[1].dtype), "dev_bf16_exact": exact(temb)}
                report["adaln_index_of_kind"] = {
                    kind: sorted(int(v) for v in hargs[2][tag == i].unique()) for i, kind in enumerate(kinds)}
                say(f"left: the device's time embedding against this code's: {report['temb']}")
            cur["x"], cur["temb_auth"], cur["t"] = x, hargs[1], time.time()
            return (x[None], temb) + tuple(hargs[2:])
        return hook

    def a_post(k):
        def hook(module, hargs, output):
            x, o_dev, o32 = cur["x"], dev(f"b{k:02d}").to(output.dtype), output[0]
            temb, index, rope = hargs[1], hargs[2], hargs[3]
            seconds32 = time.time() - cur["t"]
            m16 = copy.deepcopy(module)
            m16._forward_hooks.clear()
            m16._forward_pre_hooks.clear()
            m16 = m16.to(bf16)
            t16 = time.time()
            o16 = m16.forward(x.to(bf16)[None], temb, index, rope)[0].float()
            row = {"block": k, "own": quad(o_dev, o16, o32, base=x),
                   "state": {"D": cmp(o_dev, o32), "A": cmp(o16, o32)},
                   "x_bf16_exact": exact(x), "o_dev_bf16_exact": exact(o_dev),
                   "seconds": {"fp32": round(seconds32, 1), "bf16": round(time.time() - t16, 1)}}
            if k == 0:
                moved = {name: exact(p) for name, p in module.named_parameters()}
                report["block0_weights_bf16_exact"] = {"all": all(moved.values()),
                                                       "not": sorted(name for name, ok in moved.items() if not ok)}
            tab32, tab16, tab_auth = module.adaln_proj(temb), m16.adaln_proj(temb), module.adaln_proj(cur["temb_auth"])
            row["tables"] = {
                name: {"shape": list(t32.shape), "rms": float(t32.double().pow(2).mean().sqrt()),
                       "dev_temb_vs_this_temb": rel(t32, ta), "bf16_vs_fp32": rel(t16.float(), t32)}
                for name, t32, t16, ta in zip(names, tab32, tab16, tab_auth)}
            if keepdir is not None:
                torch.save({"names": names, "fp32": [t.clone() for t in tab32], "bf16": [t.clone() for t in tab16],
                            "this_temb": [t.clone() for t in tab_auth]}, keepdir / f"tab{k:02d}.pt")
            if k in check:
                o_auth = module.forward(x[None], cur["temb_auth"], index, rope)[0]
                report["check"][f"{k:02d}"] = cmp(o_dev, o_auth, base=x)
                say(f"left: block {k} with this code's time embedding (task 1161's figure): video "
                    f"{report['check'][f'{k:02d}']['video']['rel']:.4f} audio {report['check'][f'{k:02d}']['audio']['rel']:.4f}")
            if (src / f"b{k:02d}.n1.pt").exists():
                n1_dev, h1_dev, n2_dev = (dev(f"b{k:02d}.{name}").to(output.dtype) for name in ("n1", "h1", "n2"))

                def ops(mod, tabs, dt):
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                        t.index_select(0, index) for t in tabs)
                    r1 = mod.norm1(x.to(dt)[None])
                    n1 = r1 * (1.0 + scale_msa) + shift_msa
                    at = mod.attn(n1_dev.to(dt)[None], rope, None)
                    h1 = x.to(dt)[None] + gate_msa * at
                    r2 = mod.norm2(h1_dev.to(dt)[None])
                    n2 = r2 * (1.0 + scale_mlp) + shift_mlp
                    f = mod.ff(n2_dev.to(dt)[None])
                    o = h1_dev.to(dt)[None] + gate_mlp * f
                    return {"r1": r1[0], "n1": n1[0], "at": at[0], "h1": h1[0], "r2": r2[0], "n2": n2[0], "f": f[0],
                            "o": o[0]}

                s32, s16 = ops(module, tab32, output.dtype), ops(m16, tab16, bf16)
                f16 = {name: v.float() for name, v in s16.items()}
                report["stages"][f"{k:02d}"] = {
                    "norm1": quad(n1_dev, f16["n1"], s32["n1"]),
                    "attention": quad(h1_dev, f16["h1"], s32["h1"], base=x),
                    "norm2": quad(n2_dev, f16["n2"], s32["n2"]),
                    "ff": quad(o_dev, f16["o"], s32["o"], base=h1_dev),
                    "raw_A": {name: cmp(f16[name], s32[name]) for name in ("r1", "at", "r2", "f")},
                    "whole_block_from_ops_fp32": cmp(s32["o"], o32, base=x),
                    "dev_bf16_exact": {"n1": exact(n1_dev), "h1": exact(h1_dev), "n2": exact(n2_dev)},
                    "bf16_arm_dtypes": sorted({str(v.dtype) for v in s16.values()})}
                if keepdir is not None:
                    torch.save({"fp32": {name: s32[name].clone() for name in ("r1", "at", "r2", "f")},
                                "bf16": {name: s16[name].clone() for name in ("r1", "at", "r2", "f")}},
                               keepdir / f"b{k:02d}.ops.pt")
                del s32, s16, f16
            del m16
            gc.collect()
            report["blocks"].append(row)
            save()
            own = row["own"]
            say(f"left: block {k}: D video {own['D']['video']['rel']:.4f} audio {own['D']['audio']['rel']:.4f} text "
                f"{own['D']['text']['rel']:.4f}; A video {own['A']['video']['rel']:.4f} audio "
                f"{own['A']['audio']['rel']:.4f} text {own['A']['text']['rel']:.4f}")
            progress(stage="left", block=k, seconds=round(time.time() - cur["t"], 1))
            return o_dev[None] if k == nb - 1 else None
        return hook

    t = time.time()
    hooks = [b.register_forward_pre_hook(a_pre(k)) for k, b in enumerate(blocks)]
    hooks += [b.register_forward_hook(a_post(k)) for k, b in enumerate(blocks)]
    try:
        head = _forward(*args, **kwargs)
    finally:
        for h in hooks:
            h.remove()
    report["seconds"] = round(time.time() - t, 1)
    report["complete"] = len(report["blocks"]) == nb
    save()
    return head
