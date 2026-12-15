import glob, os, socket, time, threading
def start():
    rank=os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0')
    leg='pr2' if os.getenv("GLM_PR2") else 'stack'
    host=socket.gethostname()
    print('CLOCKMODE',leg,host,rank,flush=True)
    if rank!='0':return
    paths=sorted(glob.glob('/sys/class/tenstorrent/*/tt_aiclk'),key=lambda p:int(p.split('/')[-2].split('!')[-1]))
    fds=[os.open(p,os.O_RDONLY) for p in paths]
    def sample():
        while True:
            try:
                stamp=time.time()
                values=[int(os.pread(d,16,0)) for d in fds]
                print('SC4CLK',leg,host,'%.4f'%stamp,','.join(map(str,values)),flush=True)
            except OSError:
                break
            time.sleep(.05)
    threading.Thread(target=sample,daemon=True).start()
