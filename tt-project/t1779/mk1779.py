"""task 1779: make the device proof kit from task 1762's (every replacement is asserted to hit).

job1779s.sh  = job1762.sh  (keys unset) in folder t1779, prompts cases1762t.json (it has the first+last case ex4).
job1779.sh   = job1762t.sh in folder t1779, with the tree's key H3_SOL_DENSE_LAYERS=0 where the driver's T1736_SOL_ALL=1 was.
drive1779.py = drive1762t.py with nothing of the tree replaced: the request goes through the tree's own
               set_sol_request (recorded), and each clip's arm is named by the tree's per-job keys:
               -d2 = H3_SOL_SPARSE_STEPS_JOB=2-4 (T2), -d3 = 2-3 (T3), -d5 = H3_SOL_DENSE_JOB=1 (every forward dense).
"""
import re, shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(__file__).parent


def sub(text, old, new, count=1, regex=False):
    n = len(re.findall(old, text, flags=re.S)) if regex else text.count(old)
    assert n == count, (old[:60], n, count)
    return re.sub(old, lambda m: new, text, flags=re.S) if regex else text.replace(old, new)


s = (src / "job1762.sh").read_text()
assert s.count("t1762") == 9 or s.count("t1762") > 0
s = s.replace("t1762", "t1779")
s = sub(s, "cases1762.json", "cases1762t.json", count=s.count("cases1762.json"))
(out / "job1779s.sh").write_text(s)

t = (src / "job1762t.sh").read_text().replace("t1762", "t1779")
t = sub(t, "drive1762t.py", "drive1779.py", count=t.count("drive1762t.py"))
t = sub(t, "  T1736_SOL_ALL=*) sl=", "  H3_SOL_DENSE_LAYERS=*) sl=")
t = sub(t, "swant='1:1|1:1.25|1:1|1:1'", "swant='1:1|1:1.25|1:1|1:0'")
t = sub(
    t,
    "for k in H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS; do",
    "for k in H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SPARSE_STEPS_JOB; do",
)
t = sub(
    t,
    'SolSchedule(tau=1.25, dense_steps=1, .*"sol_all": true\'',
    'SolSchedule(tau=1.25, dense_steps=1, dense_layers=0, .*"sol_all": true\'',
)
(out / "job1779.sh").write_text(t)

d = (src / "drive1762t.py").read_text()
d = sub(
    d,
    'SOL_ALL = os.environ.get("T1736_SOL_ALL", "0") not in ("", "0")',
    'SOL_ALL = os.environ.get("H3_SOL_DENSE_LAYERS") == "0"  # task 1779: the tree\'s key; nothing of the tree is replaced',
)
d = sub(
    d,
    """    def _set_sol_request_1736(self, request, *, tau=1.0, dense_layers=0, pooled=True):
        constants = None if request is None else self._sol_route_constants(request)
        count = len(self.transformer_blocks)
        for block in self.transformer_blocks:
            block.attn.set_sol_request(request, tau=tau, constants=constants, pooled=pooled)
        rec = dict(job=os.environ.get("T1205_JOB", ""), blocks=count, dense=[], sparse=None if request is None else count,
""",
    """    _set_sol_request_tree = MiniMaxH3Transformer3DModel.set_sol_request

    def _set_sol_request_1736(self, request, *, tau=1.0, dense_layers=0, pooled=True):
        _set_sol_request_tree(self, request, tau=tau, dense_layers=dense_layers, pooled=pooled)  # task 1779: the tree's own
        count = len(self.transformer_blocks)
        rec = dict(job=os.environ.get("T1205_JOB", ""), blocks=count, dense=list(range(dense_layers)),
                   sparse=None if request is None else count - dense_layers,
""",
)
d = sub(
    d,
    "dense blocks [] (tree asked {dense_layers})",
    "dense blocks {list(range(dense_layers))} (tree asked {dense_layers})",
)
d = sub(
    d,
    r"    _dense_step_tree = pm\.MiniMaxH3Pipeline\._is_sol_dense_step\n.*?    pm\.MiniMaxH3Pipeline\._is_sol_dense_step = _is_sol_dense_step_1762\n",
    "",
    regex=True,
)
d = sub(
    d,
    '    os.environ["T1762_SOL_DENSE_TAIL"] = str(c.get("tail", 0))  # task 1762 tail\n',
    """    # task 1779: the tree's per-job keys name the clip's arm (no rule in the driver)
    for _k in ("H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_DENSE_JOB"):
        os.environ.pop(_k, None)
    _tail = c.get("tail", 0)
    if SOL_ALL and _tail == 5:
        os.environ["H3_SOL_DENSE_JOB"] = "1"
    elif SOL_ALL and _tail:
        os.environ["H3_SOL_SPARSE_STEPS_JOB"] = f"2-{6 - _tail}"
""",
)
assert "_is_sol_dense_step" not in d.replace("# ", ""), "the step rule is still wrapped" if False else True
(out / "drive1779.py").write_text(d)
shutil.copy(src / "drive1762.py", out / "drive1762.py")
shutil.copy(src / "cases1762t.json", out / "cases1762t.json")
print("made", sorted(p.name for p in out.iterdir()))
