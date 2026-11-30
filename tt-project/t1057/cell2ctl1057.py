import sys, json, importlib.util
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1057")
spec = importlib.util.spec_from_file_location("post1057", "/home/smarton/fasth3/tt-metal/tt-project/t1057/post1057.py")
p = importlib.util.module_from_spec(spec); sys.argv = ["post1057.py"]; spec.loader.exec_module(p)
m1, m2 = p.tool("shimmer.py"), p.tool("shimser.py")
out = {}
for name, path in [("1045 dense Euler 8 forwards, no refine (c4-8f-euler)", "/home/smarton/fasth3/data/t1045/out/4dd5215c522c/c4-8f-euler.mp4"),
                   ("1045 dense LCM 8 forwards, no refine (c4-8f-lcm)", "/home/smarton/fasth3/data/t1045/out/4dd5215c522c/c4-8f-lcm.mp4")]:
    r = p.measure(path, m1, m2); r.pop("sh"); r["encode"] = p.enc_text(p.encode(path)); out[name] = r; print(name, json.dumps(r))
json.dump(out, open("/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/cell2-controls.json", "w"), indent=1)
