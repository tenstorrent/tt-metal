# reconfig_tile_shape_srca

Switches unpacker A to another tile shape (face height, number of faces) without touching formats. A change of face height also needs the operation's init again: the unpacker's x end is programmed by the init, not here (llk_unpack_common.h:125-126).

Operands: `in0` on srcA

### reconfigure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tile_x_dim[in0]` | `in0.tile.face_r_dim * 16` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |

