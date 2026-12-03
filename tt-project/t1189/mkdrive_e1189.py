"""Task #1189: makes drive_e1189.py, drive_t1189.py for the corrected fix head (label lx.e), by exact replacements.

drive_t1189.py is job 335's driver and is not edited. Each replacement must match once.
python mkdrive_e1189.py  (in tt-project/t1189)
"""
from pathlib import Path

D = Path(__file__).resolve().parent
text = (D / "drive_t1189.py").read_text()


def sub(old, new):
    global text
    assert text.count(old) == 1, (text.count(old), old)
    text = text.replace(old, new)


sub('''One blx04 broker job on the tree and switches of task #1161's job 301 (the fix on ltx-rt 3159993419c8, every speed
default of ours switched back: run1189.sh)''',
    '''This copy (drive_e1189.py, label lx.e, made by mkdrive_e1189.py) runs the same plan on the corrected fix head (task
1161's four commits on ltx-rt b6a77fd244e6, tree 10709937cb22): the rows that decide come from the code that would
land. With the AdaLN tables off the pipeline calls prepare_modulation directly: each call's row shape is kept per clip
(the host's embedding has the embedding width as its last dimension, a timestep 1). Weight leaves are read, never
written: a miss converts in memory (a transformer miss stops the job).
One blx04 broker job on the switches of task #1161's job 301 (every speed default of ours switched back: rune1189.sh)''')
sub('assert m and LABEL == "lx.d" and', 'assert m and LABEL == "lx.e" and')
sub('''from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
''', '''from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

_PM_CALLS = []
_prepare_modulation0 = MiniMaxH3Transformer3DModel.prepare_modulation


def _prepare_modulation(self, timesteps, endpoint_timesteps=None):
    _PM_CALLS.append(list(timesteps.shape))
    logger.info(f"T1189 prepare_modulation: rows {list(timesteps.shape)}, host_temb {self.host_temb}")
    return _prepare_modulation0(self, timesteps, endpoint_timesteps)


MiniMaxH3Transformer3DModel.prepare_modulation = _prepare_modulation
''')
sub('''    steps, lines, dumps, adumps, fed, errs, tshapes = [], [], [], [], [], [], []
''', '''    steps, lines, dumps, adumps, fed, errs, tshapes = [], [], [], [], [], [], []
    _PM_CALLS.clear()
''')
sub('"host_time_embedding": host, "timestep_shapes": tshapes,',
    '"host_time_embedding": host, "timestep_shapes": tshapes, "prepare_modulation": list(_PM_CALLS),')
sub('''                                 None if host == (c["arm"] != "off") else f"host time embedding {host} in arm {c['arm']}",
''', '''                                 None if host == (c["arm"] != "off") else f"host time embedding {host} in arm {c['arm']}",
                                 None if _PM_CALLS and all((s[-1] != 1) == (c["arm"] != "off") for s in _PM_CALLS)
                                 else f"prepare_modulation rows {list(_PM_CALLS)} in arm {c['arm']}",
''')
sub('''    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
''', '''    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the leaves are links into other owners' caches: read them, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            _append("setup.jsonl", {"kind": "weight cache miss", "subfolder": sub})
            logger.warning(f"T1189 weight cache miss: {sub}")
            if sub.startswith("transformer"):  # converting takes minutes: no clip would fit after it
                raise RuntimeError(f"T1189 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")
            return get0()

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        return load0(tt_model, **kw)

    pm.cache.load_model = load  # stays for the whole process
    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
''')
out = D / "drive_e1189.py"
tmp = out.with_suffix(".py.tmp")
tmp.write_text(text)
tmp.rename(out)
print("made", out, len(text.splitlines()), "lines")
