import json,glob,os,sys
K='/mnt/raid/smarton/fasth3-d30u08/t1895'
for sc in ('ex4','ex2','ex5'):
    O=f'{K}/out/t1895{sc}-served'
    for f in sorted(glob.glob(O+'/*.json')):
        b=os.path.basename(f)
        if not b.startswith('t1895'+sc+'-served-') : continue
        try: d=json.load(open(f))
        except Exception as e:
            print('BAD',b,e); continue
        if 'clip' not in d: continue
        n=d.get('noise_sha256') or {}
        print(json.dumps({'clip':d['clip'].replace('t1895'+sc+'-served-',''),'job':d.get('job'),'tree':d.get('tree','')[:12],'ovl':d.get('overlay_commit','')[:12],'build':d.get('build'),'seed':d.get('seed'),'fw':d.get('forwards'),'model':d.get('model'),'by':d.get('rendered_by'),
          'sol':d.get('sol_schedule'),'dset':''.join('D' if x else 'S' for x in (d.get('sol_dense_set') or [])),'dense_ok':d.get('sol_dense_ok'),'edge_last':d.get('edge_last'),'edge_ok':d.get('edge_ok'),'sparse_fw':d.get('sparse_forwards'),'dense_tail':d.get('dense_tail'),'dsteps_env':d.get('dense_steps_env'),'sol_all':d.get('sol_all'),
          'nv':(n.get('video') or '')[:64],'na':(n.get('audio') or '')[:64],'nerr':d.get('noise_error'),'req':d.get('request'),'fshape':d.get('frames_shape'),'fsha':d.get('frames_sha256','')[:16],'asha':d.get('audio_sha256','')[:16],'ashape':d.get('audio_shape'),'lat':d.get('latent_sha256'),'load1':round(d.get('host',{}).get('load1',-1),2),'warm':d.get('warm_up_clip'),'sdpa_ok':d.get('sdpa_arm_ok'),'grid':d.get('grid'),'mode':d.get('mode'),'start':os.path.basename(d.get('start_picture') or ''),'end':os.path.basename(d.get('end_picture') or ''),'bucket':d.get('bucket'),'fps':d.get('fps')}))
