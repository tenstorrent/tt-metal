from pathlib import Path
import time,os,sys
fds=[os.open(p,os.O_RDONLY) for p in sorted(Path('/sys/class/tenstorrent').glob('*/tt_aiclk'),key=lambda p:int(p.parent.name.split('!')[-1]))]
with (Path(sys.argv[1])/'samples').open('w',buffering=1) as f:
    while True:
        print(time.perf_counter_ns(),*(int(os.pread(d,16,0)) for d in fds),file=f)
        time.sleep(.004)
