# reconfig_tile_shape_srcb

Switches unpacker B to another tile shape without touching formats (see reconfig_tile_shape_srca).

Operands: `in0` on srcB

### reconfigure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Face_x_dim[in0]` | `in0.tile.face_r_dim * 16` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |

