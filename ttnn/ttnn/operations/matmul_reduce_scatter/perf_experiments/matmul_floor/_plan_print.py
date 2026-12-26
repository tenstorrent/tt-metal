def install(pd):
    if getattr(pd, "_mf_wrapped", False):
        return
    orig = pd.make_plan

    def mp(*a, **k):
        p = orig(*a, **k)
        print(
            f"[matmul_floor plan] KB_MAX={pd.KB_MAX} D_STREAM={pd.D_STREAM} Kt={p.Kt} kb={p.kb} bm={p.bm} bn={p.bn} sb=({p.sb_h},{p.sb_w}) a_res={p.a_res} kdir={pd.KERNEL_DIR}",
            flush=True,
        )
        return p

    pd.make_plan = mp
    pd._mf_wrapped = True
