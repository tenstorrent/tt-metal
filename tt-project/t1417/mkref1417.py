"""Builds ref1417.py from ../t1412/ref1412.py: adds the served recipe on the authors' code (one pass at full size,
N forwards, a named sampler, the simple scheduler). Each edit must match exactly once. Usage: python -I mkref1417.py"""
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "t1412", "ref1412.py")).read()


def once(text, old, new, last=False):
    assert (text.count(old) == 1) or (last and text.count(old) >= 1), (old, text.count(old))
    i = text.rfind(old)
    return text[:i] + new + text[i + len(old):]


s = src
s = once(s, 'p.add_argument("--noise-only", action="store_true")\n',
         'p.add_argument("--noise-only", action="store_true")\n'
         '# task 1417: N forwards in one pass at full size (the served recipe); 0 = the card\'s two passes\n'
         'p.add_argument("--one-pass", type=int, default=0)\n'
         'p.add_argument("--sampler", default="er_sde")\n')
s = once(s, 'STEPS = {"p1": a.steps, "p2": a.refine_steps}', 'STEPS = {"p1": a.steps, "p2": a.one_pass or a.refine_steps}')
s = once(s, 'cs.KSamplerSelect.execute("er_sde")', "cs.KSamplerSelect.execute(a.sampler)")
s = once(s, 'load("p1-latent-audio").float()})\n            wav', 'load("p2-latent-audio" if a.one_pass else "p1-latent-audio").float()})\n            wav')
old_main = '''    if not have("p1-done.json"):
        run_pass("p1", empty("p1"), cs.BasicScheduler.execute(model(), "sgm_uniform", a.steps, 1.0).args[0])
    stage_upscale()
    if not have("p2-done.json"):
        latent2 = lt.LTXVConcatAVLatent.execute({"samples": load("p2-up-video").float()},
                                               {"samples": load("p1-latent-audio").float()}).args[0]
        run_pass("p2", latent2, cs.BasicScheduler.execute(model(), "simple", a.refine_steps, a.refine_denoise).args[0])
'''
new_main = '''    if a.one_pass:
        if not have("p2-done.json"):
            run_pass("p2", empty("p2"), cs.BasicScheduler.execute(model(), "simple", a.one_pass, 1.0).args[0])
    else:
        if not have("p1-done.json"):
            run_pass("p1", empty("p1"), cs.BasicScheduler.execute(model(), "sgm_uniform", a.steps, 1.0).args[0])
        stage_upscale()
        if not have("p2-done.json"):
            latent2 = lt.LTXVConcatAVLatent.execute({"samples": load("p2-up-video").float()},
                                                   {"samples": load("p1-latent-audio").float()}).args[0]
            run_pass("p2", latent2, cs.BasicScheduler.execute(model(), "simple", a.refine_steps, a.refine_denoise).args[0])
'''
s = once(s, old_main, new_main)
s = once(s, '    for tag in ("p1", "p2"):\n        seconds[tag]', '    for tag in (("p2",) if a.one_pass else ("p1", "p2")):\n        seconds[tag]')
s = once(s, '"sampler": "er_sde", "pass1"', '"sampler": a.sampler, "one_pass": a.one_pass, "pass1"')
open(os.path.join(here, "ref1417.py.new"), "w").write(s)
os.replace(os.path.join(here, "ref1417.py.new"), os.path.join(here, "ref1417.py"))
print("ref1417.py written,", len(s.splitlines()), "lines")
