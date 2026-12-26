import runpy, pathlib

d = pathlib.Path(__file__).parent
runpy.run_path(str(d / "stagger.py"), init_globals={"pd": pd, "__file__": str(d / "stagger.py")})
runpy.run_path(str(d / "kb7.py"), init_globals={"pd": pd})
