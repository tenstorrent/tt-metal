import torch, ttnn

device = ttnn.open_device(device_id=0, l1_small_size=16384)
try:

    def code_w(Co, Ci_g, kh, kw):
        o = torch.arange(Co).view(Co, 1, 1, 1) * 10000
        i = torch.arange(Ci_g).view(1, Ci_g, 1, 1) * 100
        a = torch.arange(kh).view(1, 1, kh, 1) * 10
        b = torch.arange(kw).view(1, 1, 1, kw)
        return (o + i + a + b + 1).float()

    def decode(v):
        v = int(v)
        if v == 0:
            return None
        v -= 1
        return (v // 10000, (v // 100) % 100, (v // 10) % 10, v % 10)

    def run(name, N, H, W, Ci, Co, k, groups=1, shard=None, abwd=1, layout=ttnn.ROW_MAJOR_LAYOUT):
        w = code_w(Co, Ci // groups, k, k)
        tw = ttnn.from_torch(w, ttnn.float32)
        if shard is None:
            mc = ttnn.DRAM_MEMORY_CONFIG
        else:
            mc = ttnn.create_sharded_memory_config(
                (N * H * W, Ci) if False else (1, 1, N * H * W, Ci),
                core_grid=ttnn.CoreGrid(y=2, x=2)
                if shard != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
                else ttnn.CoreGrid(y=1, x=4),
                strategy={
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ttnn.ShardStrategy.HEIGHT,
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ttnn.ShardStrategy.WIDTH,
                    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ttnn.ShardStrategy.BLOCK,
                }[shard],
            )
        cc = ttnn.Conv2dConfig(weights_dtype=ttnn.float32, act_block_w_div=abwd)
        try:
            pw = ttnn.prepare_conv_weights(
                weight_tensor=tw,
                input_memory_config=mc,
                input_layout=layout,
                weights_format="OIHW",
                in_channels=Ci,
                out_channels=Co,
                batch_size=N,
                input_height=H,
                input_width=W,
                kernel_size=(k, k),
                stride=(1, 1),
                padding=(1, 1),
                dilation=(1, 1),
                has_bias=False,
                groups=groups,
                device=device,
                input_dtype=ttnn.bfloat16,
                conv_config=cc,
            )
        except Exception as e:
            print(name, "ERR", str(e)[:300])
            return
        t = ttnn.to_torch(pw)
        print(
            name,
            "shape",
            list(pw.shape),
            "padded",
            list(pw.padded_shape),
            pw.dtype,
            pw.layout,
            pw.memory_config().memory_layout,
            pw.memory_config().buffer_type,
        )
        t2 = t.reshape(-1, t.shape[-1])
        # Row structure: for each row find decoded (i,kh,kw) of the first nonzero entry; col structure: o of row's entries
        rows = []
        for r in range(t2.shape[0]):
            nz = (t2[r] != 0).nonzero().flatten()
            if len(nz) == 0:
                rows.append(None)
                continue
            d = decode(t2[r, nz[0]].item())
            rows.append((d[1], d[2], d[3]))
        # compress rows into runs
        out = []
        prev = None
        start = 0
        for r, x in enumerate(rows + ["END"]):
            pass
        s = []
        for r, x in enumerate(rows):
            s.append(x)
        # print first 40 rows and runs summary
        runs = []
        cur = None
        for r, x in enumerate(rows):
            key = None if x is None else (x[1], x[2])
            if cur is None or cur[0] != key:
                if cur:
                    runs.append(cur)
                cur = [key, r, r, x]
            else:
                cur[2] = r
        runs.append(cur)
        print(
            "  row runs (tap(kh,kw), first,last, first_i):",
            [(a, b, c, (d[0] if d else None)) for a, b, c, d in runs][:40],
        )
        # columns: o per column from first nonzero row
        cols = []
        for c in range(t2.shape[1]):
            nz = (t2[:, c] != 0).nonzero().flatten()
            cols.append(None if len(nz) == 0 else decode(t2[nz[0], c].item())[0])
        print("  cols:", cols[:80] if len(cols) <= 80 else (cols[:40], "...", cols[-40:]))
        # check full consistency: is t2[r,c] == code(cols[c], rows[r])

    run("dram_c32", 1, 8, 8, 32, 64, 3)
    run("dram_c16", 1, 8, 8, 16, 32, 3)
    run("dram_c48", 1, 8, 8, 48, 32, 3)
    run("dram_g2", 1, 8, 8, 32, 64, 3, groups=2)
    run("dram_abwd2", 1, 8, 8, 64, 32, 3, abwd=2)
    run("height", 1, 16, 16, 32, 64, 3, shard=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    run("width", 1, 8, 8, 128, 64, 3, shard=ttnn.TensorMemoryLayout.WIDTH_SHARDED)
    run("block", 1, 16, 16, 64, 64, 3, shard=ttnn.TensorMemoryLayout.BLOCK_SHARDED)
    run("block_c48", 1, 16, 16, 96, 64, 3, shard=ttnn.TensorMemoryLayout.BLOCK_SHARDED)
finally:
    ttnn.close_device(device)
