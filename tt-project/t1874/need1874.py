"""Lists the tree files the build graph reads (sources in the manifest, headers in the deps log),
relative to the tree, so only those are copied from blx04. Run inside ns1874.sh in build_Release."""
import os, re, subprocess, sys

P = "/home/smarton/fasth3/data/builds/a29b7b89691c"
build = P + "/build_Release"
need = set()
deps = subprocess.run(["ninja", "-f", "nogen.ninja", "-t", "deps"], capture_output=True, text=True, cwd=build).stdout
for line in deps.splitlines():
    if line.startswith("    "):
        need.add(os.path.normpath(os.path.join(build, line.strip())))
for name in ("build.ninja", "CMakeFiles/rules.ninja"):
    for path in re.findall(r"(?:%s|\.\./)[^\s|$:]+" % re.escape(P), open(os.path.join(build, name)).read()):
        need.add(os.path.normpath(os.path.join(build, path)))
out = sorted(p[len(P) + 1 :] for p in need if p.startswith(P + "/") and not p.startswith(build + "/"))
sys.stdout.write("\n".join(out) + "\n")
