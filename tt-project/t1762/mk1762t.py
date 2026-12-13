#!/usr/bin/env python3
"""mk1762t.py (task 1762, dense-tail arms): writes drive1762t.py, job1762t.sh and cases1762t.json from drive1762c.py,
job1762c.sh, cases1762.json and task 1526's cases (the ex4 entry task 1736's first+last clips used). Every change is
an exact replace that must match once; the marks `task 1762 tail` / `job1762t` name each changed place."""
import json
from pathlib import Path

K = Path(__file__).resolve().parent


def rep(text, old, new, count=1):
    assert text.count(old) == count, (old[:60], text.count(old))
    return text.replace(old, new)


d = (K / "drive1762c.py").read_text()
d = rep(
    d,
    'TOKEN = re.compile(r"(w)?(h|l)?(ex4|mo|sc1|st1|st2|st3)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45|46|47|48)")',
    "# task 1762 tail: an ending -d<n> (n = 1..5) runs the clip's last n forwards dense as well (T1 = d1, T2 = d2)\n"
    'TOKEN = re.compile(\n'
    '    r"(w)?(h|l)?(ex4|mo|sc1|st1|st2|st3)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45|46|47|48)(?:-d([1-5]))?"\n'
    ")",
)
d = rep(
    d,
    '            seed=int(m.group(7)),\n',
    '            seed=int(m.group(7)),\n            tail=int(m.group(8) or 0),  # task 1762 tail\n',
)
block = '''
# task 1762 tail: T1762_SOL_DENSE_TAIL=n (set by the run loop from each clip's token, read at each denoise) runs the
# last n forwards of the denoise dense as well as the schedule's own dense ones: the tree has a key for dense FIRST
# steps only (H3_SOL_DENSE_STEPS), none for the last ones, so the one function that decides a step is wrapped here (no
# tree change). Warm-up, a low-res first stage and a pipeline without a schedule are left alone; 0 or unset: the
# tree's own answer. Both traces (dense, sparse) exist after the warm-up clip, so nothing is captured again. What
# each forward was set to goes to _DENSE_SET (the flag the transformer got), and from there to the clip's json.
_DENSE_SET = []
if SOL_ALL:
    _dense_step_tree = pm.MiniMaxH3Pipeline._is_sol_dense_step

    def _is_sol_dense_step_1762(self, step, first_stage=False, **kw):
        dense = _dense_step_tree(self, step, first_stage, **kw)
        tail = int(os.environ.get("T1762_SOL_DENSE_TAIL", "0") or 0)
        job = kw.get("job")
        if dense or not tail or first_stage or self._sol_schedule is None or self._warming or job is None:
            return dense
        return step >= job[1] - tail

    pm.MiniMaxH3Pipeline._is_sol_dense_step = _is_sol_dense_step_1762
    _set_dense_tree = MiniMaxH3Transformer3DModel.set_sol_dense_step

    def _set_sol_dense_step_1762(self, dense):
        _DENSE_SET.append(bool(dense))
        return _set_dense_tree(self, dense)

    MiniMaxH3Transformer3DModel.set_sol_dense_step = _set_sol_dense_step_1762

'''
d = rep(d, "    MiniMaxH3Transformer3DModel.set_sol_request = _set_sol_request_1736\n", "    MiniMaxH3Transformer3DModel.set_sol_request = _set_sol_request_1736\n" + block)
d = rep(
    d,
    "    sol0 = len(_SOL_HANDED)  # t1739: the requests handed to the blocks from here on are this clip's\n",
    "    sol0 = len(_SOL_HANDED)  # t1739: the requests handed to the blocks from here on are this clip's\n"
    "    dense0 = len(_DENSE_SET)  # task 1762 tail: the flags set from here on are this clip's forwards\n"
    '    os.environ["T1762_SOL_DENSE_TAIL"] = str(c.get("tail", 0))  # task 1762 tail\n',
)
d = rep(
    d,
    '        rec["sol_handed"] = [{k: v for k, v in x.items() if k != "job"} for x in _SOL_HANDED[sol0:]]\n',
    '        rec["sol_handed"] = [{k: v for k, v in x.items() if k != "job"} for x in _SOL_HANDED[sol0:]]\n'
    "        # task 1762 tail: the dense flag each forward of this call was set to, and the tail asked\n"
    '        rec["dense_tail"] = c.get("tail", 0)\n'
    '        rec["sol_dense_set"] = list(_DENSE_SET[dense0:])\n'
    '        want = [i == 0 or i >= forwards - c.get("tail", 0) for i in range(forwards)]\n'
    "        # judged on the call's last denoise (a warm-up denoise inside the call, if any, comes before it)\n"
    '        rec["sol_dense_ok"] = rec["sol_dense_set"][-forwards:] == want\n'
    "        logger.info(f\"T1762 tail {name}: tail {rec['dense_tail']}, dense flags {rec['sol_dense_set']}, ok={rec['sol_dense_ok']}\")\n",
)
(K / "drive1762t.py").write_text(d)

j = (K / "job1762c.sh").read_text()
n = j.count("drive1762c.py")
j = j.replace("drive1762c.py", "drive1762t.py")
m = j.count("cases1762.json")
j = j.replace("cases1762.json", "cases1762t.json")
j = rep(
    j,
    "#!/bin/bash\n",
    "#!/bin/bash\n# job1762t.sh (task 1762, dense-tail arms; mark `job1762t`): job1762c.sh with the driver drive1762t.py and the\n"
    "# prompts cases1762t.json (cases1762.json plus task 1526's ex4, the first+last prompt of task 1736's clips). A clip\n"
    "# token ending in -d<n> runs its last n forwards dense as well (T1 = -d1, T2 = -d2); after the run each clip's\n"
    "# line `T1762 tail ... ok=` must say True, else ROWS-FAILED. Nothing else differs from job1762c.sh, whose text follows.\n",
)
j = rep(
    j,
    '    || bad="${bad:+$bad; }arm sol5d1 is not what ran: $nsch of $nclip clips with its schedule and sol_all, $nreq requests handed to every block (lines \'T1205 clip\' and \'T1736 sol request\' in $LOG)"\n',
    '    || bad="${bad:+$bad; }arm sol5d1 is not what ran: $nsch of $nclip clips with its schedule and sol_all, $nreq requests handed to every block (lines \'T1205 clip\' and \'T1736 sol request\' in $LOG)"\n'
    "  # job1762t: every clip's forwards got the dense flags its token asks (the driver's line, one a clip)\n"
    "  tok=$(grep -ac 'T1762 tail .* ok=True' $LOG); tno=$(grep -ac 'T1762 tail .* ok=False' $LOG)\n"
    '  job_say "dense tail ($LABEL): flags as the token asks in $tok clips, NOT in $tno"\n'
    '  [ "$tno" = 0 ] && [ "$tok" = "$nclip" ] || bad="${bad:+$bad; }dense-tail flags: ok in $tok of $nclip clips, not in $tno (lines \'T1762 tail\' in $LOG)"\n',
)
(K / "job1762t.sh").write_text(j)
(K / "job1762t.sh").chmod(0o755)

c = json.loads((K / "cases1762.json").read_text())
c["ex4"] = json.loads((K.parent / "t1526" / "cases1526.json").read_text())["ex4"]
(K / "cases1762t.json").write_text(json.dumps(c, indent=1) + "\n")
print("driver names replaced", n, "cases names replaced", m, "ex4 keys", sorted(c["ex4"]))
