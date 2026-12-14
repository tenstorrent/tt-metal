# t1857: TT Console LightX2V clips of scene A (garden centre of task 1831) with its start + last pictures, seeds 42-44,
# for the still-area flicker comparison on equal encodes. A thin wrapper over tt-project/t1745/console1745.py (pattern:
# t1764/console1764.py): that script reads the TT Cloud key itself; this file never sees it.
# The Console model takes no reference sheet: the prompt is the scene's text after 'Generated video: ' with 'The cat of
# the reference sheet' written as 'A ginger tabby cat' (cases1857.json).
# usage: python -I console1857.py OUT_ROOT nvs-e-s42 nvs-e-s43 nvs-e-s44
import importlib.util, json, re, sys

R = "/home/smarton/fasth3/tt-metal/tt-project"
spec = importlib.util.spec_from_file_location("console1745", R + "/t1745/console1745.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
c.CASES = json.load(open(R + "/t1857/cases1857.json"))
c.PIC = "/home/smarton/fasth3/data/ref-cells-base/in-novel/first.png"
c.LAST = "/home/smarton/fasth3/data/ref-cells-base/in-novel/last.png"
c.TOKEN = re.compile(r"(nv)s-(e)-s(42|43|44)()$")
if __name__ == "__main__":
    ok = [c.one(sys.argv[1], t) for t in sys.argv[2:]]
    print("done", sum(ok), "of", len(ok), flush=True)
