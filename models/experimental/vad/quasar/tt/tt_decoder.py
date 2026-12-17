# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.vad.quasar.tt.tt_host_fallback import index, qttnn
from models.experimental.vad.quasar.tt.common import activation_memory_config
from models.experimental.vad.quasar.tt.tt_base_transformer_layer import TtBaseTransformerLayer
from models.experimental.vad.quasar.tt.tt_utils import inverse_sigmoid


class TtDetectionTransformerDecoder:
    def __init__(self, num_layers, embed_dim, num_heads, spatial_shapes_hw, params, params_branches, device):
        self.return_intermediate = True
        self.device = device
        self.params = params
        self.params_branches = params_branches
        self.layers = [
            TtBaseTransformerLayer(
                params.layers[f"layer{i}"],
                self.device,
                attn_cfgs=[
                    {
                        "type": "MultiheadAttention",
                        "embed_dims": embed_dim,
                        "num_heads": num_heads,
                    },
                    {
                        "type": "CustomMSDeformableAttention",
                        "embed_dims": embed_dim,
                        "num_levels": 1,
                        "spatial_shapes_hw": spatial_shapes_hw,
                    },
                ],
                ffn_cfgs={
                    "type": "FFN",
                    "embed_dims": embed_dim,
                    "feedforward_channels": 512,
                    "num_fcs": 2,
                    "ffn_drop": 0.0,
                    "act_cfg": {"type": "ReLU", "inplace": True},
                },
                operation_order=("self_attn", "norm", "cross_attn", "norm", "ffn", "norm"),
                norm_cfg={"type": "LN"},
                init_cfg=None,
                batch_first=False,
                kwargs={
                    "feedforward_channels": 512,
                    "act_cfg": {"type": "ReLU", "inplace": True},
                    "ffn_num_fcs": 2,
                },
            )
            for i in range(num_layers)
        ]

    def __call__(
        self,
        query,
        key=None,
        value=None,
        query_pos=None,
        reference_points=None,
        reg_branches=None,
        cls_branches=None,
        **kwargs,
    ):
        output = query
        intermediate = []
        intermediate_reference_points = []
        for lid, layer in enumerate(self.layers):
            # Row major: tiled, the unsqueezed (1, 2) slices would each pad to a whole tile.
            reference_points_input = qttnn.to_layout(index(reference_points)[..., :2], ttnn.ROW_MAJOR_LAYOUT)
            reference_points_input = qttnn.unsqueeze(reference_points_input, 2)
            output = layer(
                output,
                key=key,
                value=value,
                query_pos=query_pos,
                reference_points=reference_points_input,
            )
            output = qttnn.permute(output, (1, 0, 2))

            if reg_branches is not None:
                # Select reg_branch layers for current lid
                layers = self.params_branches.reg_branches[str(lid)]

                tmp = output
                for i in range(3):
                    tmp = qttnn.linear(
                        tmp,
                        layers[str(i)].weight,
                        bias=layers[str(i)].bias,
                        memory_config=activation_memory_config(self.device, tmp, layers[str(i)].weight.shape[-1]),
                    )
                    if i < 2:
                        tmp = qttnn.relu(tmp)
                assert reference_points.shape[-1] == 3

                updated_xy = qttnn.add(
                    index(tmp)[..., :2], inverse_sigmoid(index(reference_points)[..., :2])
                )  # shape (..., 2)
                updated_z = qttnn.add(
                    index(tmp)[..., 4:5], inverse_sigmoid(index(reference_points)[..., 2:3])
                )  # shape (..., 1)

                new_reference_points = qttnn.concat(
                    [updated_xy, updated_z], dim=-1, memory_config=activation_memory_config(self.device, updated_xy, 3)
                )
                ttnn.deallocate(tmp)
                new_reference_points = qttnn.sigmoid(
                    new_reference_points, memory_config=activation_memory_config(self.device, new_reference_points)
                )

                reference_points = new_reference_points

            output = qttnn.permute(output, (1, 0, 2))
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            a = qttnn.stack(intermediate, dim=0)
            b = qttnn.stack(intermediate_reference_points, dim=0)
            return a, b
        return output, reference_points


class TtMapDetectionTransformerDecoder:
    def __init__(self, num_layers, embed_dim, num_heads, spatial_shapes_hw, params, params_branches, device):
        self.return_intermediate = True
        self.device = device
        self.params = params
        self.params_branches = params_branches
        self.layers = [
            TtBaseTransformerLayer(
                params.layers[f"layer{i}"],
                self.device,
                attn_cfgs=[
                    {
                        "type": "MultiheadAttention",
                        "embed_dims": embed_dim,
                        "num_heads": num_heads,
                    },
                    {
                        "type": "CustomMSDeformableAttention",
                        "embed_dims": embed_dim,
                        "num_levels": 1,
                        "spatial_shapes_hw": spatial_shapes_hw,
                    },
                ],
                ffn_cfgs={
                    "type": "FFN",
                    "embed_dims": embed_dim,
                    "feedforward_channels": 512,
                    "num_fcs": 2,
                    "ffn_drop": 0.0,
                    "act_cfg": {"type": "ReLU", "inplace": True},
                },
                operation_order=("self_attn", "norm", "cross_attn", "norm", "ffn", "norm"),
                norm_cfg={"type": "LN"},
                init_cfg=None,
                batch_first=False,
                kwargs={
                    "feedforward_channels": 512,
                    "act_cfg": {"type": "ReLU", "inplace": True},
                    "ffn_num_fcs": 2,
                },
            )
            for i in range(num_layers)
        ]

    def __call__(
        self,
        query,
        key=None,
        value=None,
        query_pos=None,
        reference_points=None,
        map_reg_branches=None,
        cls_branches=None,
        **kwargs,
    ):
        output = query
        intermediate = []
        intermediate_reference_points = []
        for lid, layer in enumerate(self.layers):
            # Row major: tiled, the unsqueezed (1, 2) slices would each pad to a whole tile.
            reference_points_input = qttnn.to_layout(index(reference_points)[..., :2], ttnn.ROW_MAJOR_LAYOUT)
            reference_points_input = qttnn.unsqueeze(reference_points_input, 2)
            output = layer(
                output,
                key=key,
                value=value,
                query_pos=query_pos,
                reference_points=reference_points_input,
            )
            output = qttnn.permute(output, (1, 0, 2))

            if map_reg_branches is not None:
                layers = self.params_branches.map_reg_branches[str(lid)]

                tmp = output
                for i in range(3):
                    tmp = qttnn.linear(
                        tmp,
                        layers[str(i)].weight,
                        bias=layers[str(i)].bias,
                        memory_config=activation_memory_config(self.device, tmp, layers[str(i)].weight.shape[-1]),
                    )
                    if i < 2:  # Apply ReLU after the first two layers
                        tmp = qttnn.relu(tmp)

                assert reference_points.shape[-1] == 2

                updated_xy = qttnn.add(index(tmp)[..., :2], inverse_sigmoid(index(reference_points)[..., :2]))

                new_reference_points = qttnn.concat(
                    [updated_xy], dim=-1, memory_config=activation_memory_config(self.device, updated_xy)
                )

                ttnn.deallocate(tmp)
                new_reference_points = qttnn.sigmoid(new_reference_points)

                reference_points = new_reference_points

            output = qttnn.permute(output, (1, 0, 2))
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            a = qttnn.stack(intermediate, dim=0)
            b = qttnn.stack(intermediate_reference_points, dim=0)
            return a, b
        return output, reference_points


class TtCustomTransformerDecoder:
    def __init__(self, params, device, num_layers, return_intermediate=False, embed_dim=256, num_heads=8):
        super(TtCustomTransformerDecoder, self).__init__()
        self.device = device
        self.params = params
        self.return_intermediate = return_intermediate
        self.fp16_enabled = False
        self.layers = [
            TtBaseTransformerLayer(
                params.layers[f"layer{i}"],
                self.device,
                attn_cfgs=[
                    {
                        "type": "MultiheadAttention",
                        "embed_dims": 256,
                        "num_heads": 8,
                    }
                ],
                ffn_cfgs={
                    "type": "FFN",
                    "embed_dims": 256,
                    "feedforward_channels": 512,
                    "num_fcs": 2,
                    "act_cfg": {"type": "ReLU", "inplace": True},
                },
                operation_order=("cross_attn", "norm", "ffn", "norm"),
                norm_cfg={"type": "LN"},
                init_cfg=None,
                batch_first=False,
                kwargs={"feedforward_channels": 512},
            )
            for i in range(num_layers)
        ]

    def __call__(
        self,
        query,
        key=None,
        value=None,
        query_pos=None,
        key_pos=None,
        attn_masks=None,
        key_padding_mask=None,
        *args,
        **kwargs,
    ):
        intermediate = []
        for lid, layer in enumerate(self.layers):
            query = layer(
                query=query,
                key=key,
                value=value,
                query_pos=query_pos,
                key_pos=key_pos,
                attn_masks=attn_masks,
                key_padding_mask=key_padding_mask,
                *args,
                **kwargs,
            )

            if self.return_intermediate:
                intermediate.append(query)

        if self.return_intermediate:
            return qttnn.stack(intermediate, dim=0)

        return query
