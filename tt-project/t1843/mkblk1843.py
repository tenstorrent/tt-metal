# mkblk1843.py REF1517 OUT: writes blk1843.py = task 1792's ref1517.py with one block of passive recorders added
# (task 1843). Nothing else of the file changes; the added block only reads module outputs.
import sys
src = open(sys.argv[1]).read()
anchor = "transformer.register_forward_hook(after_forward, with_kwargs=True)\n"
assert src.count(anchor) == 1
add = r'''
# ---- task 1843: passive block recorders (the outputs of the transformer's parts for the first forwards) ----
# BLK1843_FORWARDS=N keeps, for each of the first N forwards this process computes (by the loop's index), the output
# of every top-level part, of every transformer block and (BLK1843_SUB) of each block's own children, under
# blocks-f<index+1>/. BLK1843_STOP_AFTER=K ends the process once forward K is on disk. A save that fails is logged
# and the render goes on.
BLK_N = int(os.environ.get("BLK1843_FORWARDS", "0") or 0)
BLK_STOP = int(os.environ.get("BLK1843_STOP_AFTER", "0") or 0)
_sub = os.environ.get("BLK1843_SUB", "")
if BLK_N:
    def blk_put(name, value):
        try:
            i = forward["n"]
            if i >= BLK_N:
                return
            d = out / f"blocks-f{i + 1}"
            d.mkdir(exist_ok=True)
            vals = value if isinstance(value, (tuple, list)) else (value,)
            for k, v in enumerate(vals):
                if torch.is_tensor(v):
                    f = d / (name + ("" if len(vals) == 1 else f".{k}") + ".pt")
                    torch.save(v.detach().clone(), str(f) + ".tmp")
                    os.replace(str(f) + ".tmp", f)
        except Exception as error:  # never the render's problem
            say(f"blk1843: {name} not saved: {error!r}")

    def blk_hook(name):
        return lambda module, args, output: blk_put(name, output)

    blk_points = []
    for name, module in transformer.named_children():
        if isinstance(module, torch.nn.ModuleList):
            continue
        module.register_forward_hook(blk_hook(name))
        blk_points.append(name)
    blk_dropped = []
    for i, block in enumerate(transformer.transformer_blocks):
        if type(block).__name__ == "DroppedBlock":
            blk_dropped.append(i)
            continue
        block.register_forward_hook(blk_hook(f"block{i:02d}"))
        if _sub == "all" or str(i) in _sub.split(","):
            for sub, module in block.named_children():
                module.register_forward_hook(blk_hook(f"block{i:02d}.{sub}"))
    _time_embedding = transformer.time_embedding

    def blk_time_embedding(timestep, endpoint_timestep):
        value = _time_embedding(timestep, endpoint_timestep)
        blk_put("temb", value)
        return value

    transformer.time_embedding = blk_time_embedding

    def blk_pre(module, args, kwargs):
        i = forward["n"]
        if i < BLK_N:
            try:
                d = out / f"blocks-f{i + 1}"
                d.mkdir(exist_ok=True)
                torch.save({k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()
                            if k != "attention_kwargs"}, d / "inputs.pt")
            except Exception as error:
                say(f"blk1843: inputs not saved: {error!r}")

    def blk_post(module, args, kwargs, output):
        if BLK_STOP and forward["n"] >= BLK_STOP:
            say(f"blk1843: forward {forward['n']} is on disk, BLK1843_STOP_AFTER={BLK_STOP}: ending here (no decode)")
            (out / "BLK-DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
            sys.stdout.flush()
            os._exit(0)

    transformer.register_forward_pre_hook(blk_pre, with_kwargs=True)
    transformer.register_forward_hook(blk_post, with_kwargs=True)
    say(f"blk1843: recording the first {BLK_N} forwards; top-level parts {blk_points}; dropped blocks {blk_dropped}; "
        f"children of a block {[n for n, _ in next(b for b in transformer.transformer_blocks if type(b).__name__ != 'DroppedBlock').named_children()]}; "
        f"dtypes {sorted({(n.split('.')[0], str(p.dtype)) for n, p in transformer.named_parameters()})}")
'''
open(sys.argv[2], "w").write(src.replace(anchor, anchor + add))
