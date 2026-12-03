import sys; sys.path.insert(0,'.')
from tbin import read_header
C=sys.argv[1]
for n in sys.argv[2:]:
    for ax in (0,1):
        nn=n.replace('tpaxis0','tpaxis%d'%ax)
        h=read_header(f"{C}/mesh4x4.tpaxis{ax}/{nn}")
        print(ax, nn[:60], 'hs',h.header_size,'fs',h.file_size,'mesh',h.mesh_shape,'dist',h.dist_shape,'pl',h.placements,'topo',h.has_topology)
        print('   shards', [(s.coord.values, s.offset//1, s.size) for s in h.shards][:16])
        print('   topo', [c.values for c in h.topo_coords])
