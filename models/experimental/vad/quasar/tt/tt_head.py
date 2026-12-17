# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import ttnn
from models.experimental.vad.quasar.tt.tt_host_fallback import index, qttnn
from models.experimental.vad.quasar.tt.common import interleaved_memory_config, kept_memory_config
from models.experimental.vad.quasar.tt.tt_lanenet import TtLaneNet
from models.experimental.vad.quasar.tt.tt_decoder import TtCustomTransformerDecoder
from models.experimental.vad.quasar.tt.tt_transformer import TtVADPerceptionTransformer
from models.experimental.vad.reference.base_box3d import LiDARInstance3DBoxes
from models.experimental.vad.quasar.tt.tt_utils import inverse_sigmoid, bbox_xyxy_to_cxcywh
from models.experimental.vad.quasar.tt.tt_nms_free_coder import (
    TtVADDetectionCoder,
    TtVADMapCoder,
    compact_detections,
    compact_map,
)


class TtLearnedPositionalEncoding:
    def __init__(
        self,
        params,
        device,
        num_feats,
        row_num_embed=50,
        col_num_embed=50,
        init_cfg=dict(type="Uniform", layer="Embedding"),
    ):
        super(TtLearnedPositionalEncoding, self).__init__()
        self.row_embed = qttnn.embedding
        self.col_embed = qttnn.embedding
        self.params = params
        self.device = device
        self.num_feats = num_feats
        self.row_num_embed = row_num_embed
        self.col_num_embed = col_num_embed

    def __call__(self, mask):
        _, h, w = mask.shape
        x = ttnn.arange(w, device=self.device, memory_config=ttnn.L1_MEMORY_CONFIG)
        y = ttnn.arange(h, device=self.device, memory_config=ttnn.L1_MEMORY_CONFIG)
        x_embed = self.col_embed(
            x,
            weight=self.params.col_embed.weight,
            layout=ttnn.TILE_LAYOUT,
        )
        y_embed = self.row_embed(y, weight=self.params.row_embed.weight, layout=ttnn.TILE_LAYOUT)
        repeated = interleaved_memory_config(self.device, h * w * x_embed.shape[-1])
        x_embed = qttnn.unsqueeze(x_embed, 0)
        x_embed = qttnn.repeat(x_embed, (h, 1, 1), memory_config=repeated)
        y_embed = qttnn.unsqueeze(y_embed, 1)
        y_embed = qttnn.repeat(y_embed, (1, w, 1), memory_config=repeated)

        out = qttnn.concat(
            (x_embed, y_embed),
            dim=-1,
            memory_config=interleaved_memory_config(self.device, h * w * (x_embed.shape[-1] + y_embed.shape[-1])),
        )
        ttnn.deallocate(y_embed)
        ttnn.deallocate(x_embed)
        out = qttnn.permute(out, (2, 0, 1))
        out = qttnn.unsqueeze(out, 0)
        out = qttnn.repeat(out, (mask.shape[0], 1, 1, 1))
        pos = out
        return pos


class TtVADHead:
    def __init__(
        self,
        *args,
        params,
        device,
        feat_hw,
        img_shape,
        with_box_refine=False,
        as_two_stage=False,
        bbox_coder=None,
        bev_h=30,
        bev_w=30,
        fut_ts=6,
        fut_mode=6,
        map_bbox_coder=None,
        map_num_vec=20,
        map_num_pts_per_vec=2,
        map_query_embed_type="all_pts",
        map_transform_method="minmax",
        tot_epoch=None,
        use_traj_lr_warmup=False,
        motion_decoder=None,
        motion_map_decoder=None,
        use_pe=False,
        motion_det_score=None,
        map_thresh=0.5,
        dis_thresh=0.2,
        pe_normalization=True,
        ego_his_encoder=None,
        ego_fut_mode=3,
        ego_agent_decoder=None,
        ego_map_decoder=None,
        query_thresh=None,
        query_use_fix_pad=None,
        ego_lcf_feat_idx=None,
        valid_fut_ts=6,
        **kwargs,
    ):
        super(TtVADHead, self).__init__()
        self.params = params
        self.device = device
        self.embed_dims = 256
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.fp16_enabled = False
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode
        self.tot_epoch = tot_epoch
        self.use_traj_lr_warmup = use_traj_lr_warmup
        self.motion_decoder = motion_decoder
        self.motion_map_decoder = motion_map_decoder
        self.use_pe = use_pe
        self.motion_det_score = motion_det_score
        self.map_thresh = map_thresh
        self.dis_thresh = dis_thresh
        self.pe_normalization = pe_normalization
        self.ego_his_encoder = ego_his_encoder
        self.ego_fut_mode = ego_fut_mode
        self.ego_agent_decoder = ego_agent_decoder
        self.ego_map_decoder = ego_map_decoder
        self.query_thresh = query_thresh
        self.query_use_fix_pad = query_use_fix_pad
        self.ego_lcf_feat_idx = ego_lcf_feat_idx
        self.valid_fut_ts = valid_fut_ts
        self.num_reg_fcs = 2
        self.cls_out_channels = 10
        self.map_cls_out_channels = 3

        self.positional_encoding = TtLearnedPositionalEncoding(
            params.head.positional_encoding, device, self.embed_dims // 2, row_num_embed=100, col_num_embed=100
        )

        self.transformer = TtVADPerceptionTransformer(
            params=params.head.transformer,
            params_branches=params.head.branches,
            device=device,
            bev_h=bev_h,
            bev_w=bev_w,
            feat_hw=feat_hw,
            img_shape=img_shape,
            rotate_prev_bev=True,
            use_shift=True,
            use_can_bus=True,
            decoder=True,
            map_decoder=True,
            embed_dims=256,
        )

        self.with_box_refine = with_box_refine
        self.as_two_stage = as_two_stage

        self.bbox_coder = bbox_coder
        self.pc_range = self.bbox_coder["pc_range"]

        self.real_w = self.pc_range[3] - self.pc_range[0]
        self.real_h = self.pc_range[4] - self.pc_range[1]

        self.map_bbox_coder = map_bbox_coder
        self.det_coder = TtVADDetectionCoder(
            bbox_coder["pc_range"],
            bbox_coder["post_center_range"],
            max_num=bbox_coder["max_num"],
            num_classes=bbox_coder["num_classes"],
        )
        self.map_coder = TtVADMapCoder(
            map_bbox_coder["pc_range"],
            map_bbox_coder["post_center_range"],
            max_num=map_bbox_coder["max_num"],
            num_classes=map_bbox_coder["num_classes"],
        )
        self.map_query_embed_type = map_query_embed_type
        self.map_transform_method = map_transform_method
        self.map_num_vec = map_num_vec
        self.map_num_pts_per_vec = map_num_pts_per_vec

        if not self.as_two_stage:
            self.bev_embedding = self.params.head.bev_embedding
            self.query_embedding = self.params.head.query_embedding
            if self.map_query_embed_type == "all_pts":
                self.map_query_embedding = self.params.head.map_query_embedding
            elif self.map_query_embed_type == "instance_pts":
                self.map_query_embedding = None
                self.map_instance_embedding = self.params.head.map_instance_embedding
                self.map_pts_embedding = self.params.head.map_pts_embedding

        if self.motion_decoder is not None:
            self.motion_decoder = TtCustomTransformerDecoder(self.params.head.motion_decoder, self.device, num_layers=1)
            self.motion_mode_query = self.params.head.motion_mode_query
            if self.use_pe:
                self.pos_mlp_sa = qttnn.linear
        else:
            raise NotImplementedError("Not implement yet")

        if self.motion_map_decoder is not None:
            self.lane_encoder = TtLaneNet(self.params.head.lane_encoder, self.device, 256, 128, 3)

            self.motion_map_decoder = TtCustomTransformerDecoder(
                self.params.head.motion_map_decoder, self.device, num_layers=1
            )
            if self.use_pe:
                self.pos_mlp = qttnn.linear

        if self.ego_his_encoder is not None:
            self.ego_his_encoder = TtLaneNet(self.params.head.lane_encoder, self.device, 2, self.embed_dims // 2, 3)
        else:
            self.ego_query = qttnn.embedding

        if self.ego_agent_decoder is not None:
            self.ego_agent_decoder = TtCustomTransformerDecoder(
                self.params.head.ego_agent_decoder, self.device, num_layers=1
            )
            if self.use_pe:
                self.ego_agent_pos_mlp = qttnn.linear

        if self.ego_map_decoder is not None:
            self.ego_map_decoder = TtCustomTransformerDecoder(
                self.params.head.ego_map_decoder, self.device, num_layers=1
            )
            if self.use_pe:
                self.ego_map_pos_mlp = qttnn.linear

        # The BEV positional encoding depends only on the BEV grid (bs=1).
        bev_mask = qttnn.zeros((1, self.bev_h, self.bev_w), device=self.device, dtype=ttnn.bfloat16)
        bev_pos = qttnn.to_layout(self.positional_encoding(bev_mask), layout=ttnn.ROW_MAJOR_LAYOUT)
        self.bev_pos = qttnn.to_memory_config(bev_pos, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(bev_mask)

        # Constant device tensors (zeros/ones/arange) the forward uses with fixed
        # shapes. Creating one is a host->device fill, so every shape is built
        # here; the forward only clones them and fails on a shape it lacks.
        self._const_zeros_cache = {}
        self._const_ones_cache = {}
        self._base_idx_cache = {}
        self._consts_frozen = False
        num_agents = self.query_embedding.weight.shape[0]
        num_motion_queries = num_agents * self.fut_mode
        self._const_zeros((1, num_motion_queries, 2), layout=ttnn.TILE_LAYOUT)
        self._const_zeros((num_motion_queries, 1, self.embed_dims), layout=ttnn.TILE_LAYOUT)
        self._const_ones((num_motion_queries, 1, 2), layout=ttnn.TILE_LAYOUT)
        self._const_zeros((num_motion_queries, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self._const_zeros((1, 1, 2), layout=ttnn.TILE_LAYOUT)
        if self.query_use_fix_pad:
            self._const_zeros((1, 1, self.embed_dims), layout=ttnn.TILE_LAYOUT)
            self._const_ones((1, 1, 2), layout=ttnn.TILE_LAYOUT)
            self._const_zeros((1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self._arange_base(self.map_num_vec, self.map_num_pts_per_vec)
        self._consts_frozen = True

    def prepare_frame(self, img_metas):
        """Host-side per-frame inputs; call before every forward."""
        self.transformer.prepare_frame(img_metas, grid_length=(self.real_h / self.bev_h, self.real_w / self.bev_w))

    def _const_tensor(self, create_fn, cache, shape, dtype=None, layout=None):
        key = (tuple(shape), dtype, layout)
        t = cache.get(key)
        if t is None:
            assert not self._consts_frozen, f"constant {key} was not built in __init__"
            kw = {}
            if dtype is not None:
                kw["dtype"] = dtype
            if layout is not None:
                kw["layout"] = layout
            t = create_fn(shape, device=self.device, **kw)
            cache[key] = t
        return qttnn.clone(t)

    def _const_zeros(self, shape, dtype=None, layout=None):
        return self._const_tensor(qttnn.zeros, self._const_zeros_cache, shape, dtype, layout)

    def _const_ones(self, shape, dtype=None, layout=None):
        return self._const_tensor(qttnn.ones, self._const_ones_cache, shape, dtype, layout)

    def _arange_base(self, count, num_pts):
        key = (count, num_pts)
        t = self._base_idx_cache.get(key)
        if t is None:
            assert not self._consts_frozen, f"index base {key} was not built in __init__"
            t = qttnn.multiply(ttnn.arange(0, count, dtype=ttnn.uint32, device=self.device), num_pts)
            self._base_idx_cache[key] = t
        return t

    def __call__(
        self,
        mlvl_feats,
        img_metas,
        prev_bev=None,
        only_bev=False,
        ego_his_trajs=None,
        ego_lcf_feat=None,
    ):
        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        if not self.as_two_stage:
            object_query_embeds = self.query_embedding.weight

        if self.map_query_embed_type == "all_pts":
            map_query_embeds = self.map_query_embedding.weight
        elif self.map_query_embed_type == "instance_pts":
            map_pts_embeds = qttnn.unsqueeze(self.map_pts_embedding.weight, 0)
            map_instance_embeds = qttnn.unsqueeze(self.map_instance_embedding.weight, 1)
            map_query_embeds = qttnn.add(map_pts_embeds, map_instance_embeds)
            map_query_embeds = qttnn.reshape(
                map_query_embeds, (map_query_embeds.shape[0] * map_query_embeds.shape[1], map_query_embeds.shape[2])
            )

        bev_queries = self.bev_embedding.weight
        assert bs == 1, "the BEV positional encoding is built for bs=1"
        bev_pos = self.bev_pos

        if only_bev:  # only use encoder to obtain BEV features, TODO: refine the workaround
            return self.transformer.get_bev_features(
                mlvl_feats,
                bev_queries,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h, self.real_w / self.bev_w),
                bev_pos=bev_pos,
                img_metas=img_metas,
                prev_bev=prev_bev,
            )
        else:
            outputs = self.transformer(
                mlvl_feats,
                bev_queries,
                object_query_embeds,
                map_query_embeds,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h, self.real_w / self.bev_w),
                bev_pos=bev_pos,
                reg_branches=True if self.with_box_refine else None,  # noqa:E501
                cls_branches=True if self.as_two_stage else None,
                map_reg_branches=True if self.with_box_refine else None,  # noqa:E501
                map_cls_branches=True if self.as_two_stage else None,
                img_metas=img_metas,
                prev_bev=prev_bev,
            )
        (
            bev_embed,
            hs,
            init_reference,
            inter_references,
            map_hs,
            map_init_reference,
            map_inter_references,
        ) = outputs

        hs = qttnn.permute(hs, (0, 2, 1, 3))
        outputs_classes = []
        outputs_coords = []
        outputs_coords_bev = []
        outputs_trajs = []
        outputs_trajs_classes = []

        map_hs = qttnn.permute(map_hs, (0, 2, 1, 3))
        map_outputs_classes = []
        map_outputs_coords = []
        map_outputs_pts_coords = []
        map_outputs_coords_bev = []

        for lvl in range(hs.shape[0]):
            reference = init_reference if lvl == 0 else inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)

            cls_layers = self.params.head.branches.cls_branches[str(lvl)]
            cls_tmp = index(hs)[lvl]

            for i in range(0, 5, 2):
                cls_tmp = qttnn.linear(
                    cls_tmp,
                    cls_layers[str(i)].weight,
                    bias=cls_layers[str(i)].bias,
                    memory_config=kept_memory_config(self.device, cls_tmp, cls_layers[str(i)].weight.shape[-1]),
                )

                norm_key = f"{i+1}_norm"
                if norm_key in cls_layers:
                    norm_layer = cls_layers[norm_key]
                    cls_tmp = qttnn.layer_norm(cls_tmp, weight=norm_layer.weight, bias=norm_layer.bias)

                if i < 4:
                    cls_tmp = qttnn.relu(cls_tmp)

            outputs_class = cls_tmp
            reg_layers = self.params.head.branches.reg_branches[str(lvl)]

            tmp = index(hs)[lvl]

            for i in range(3):
                tmp = qttnn.linear(
                    tmp,
                    reg_layers[str(i)].weight,
                    bias=reg_layers[str(i)].bias,
                    memory_config=kept_memory_config(self.device, tmp, reg_layers[str(i)].weight.shape[-1]),
                )
                if i < 2:
                    tmp = qttnn.relu(tmp)

            updated_xy = qttnn.add(index(tmp)[..., 0:2], index(reference)[..., 0:2])
            updated_xy = qttnn.sigmoid(updated_xy)
            updated_z = qttnn.add(index(tmp)[..., 4:5], index(reference)[..., 2:3])
            updated_z = qttnn.sigmoid(updated_z)

            outputs_coords_bev.append(
                qttnn.clone(updated_xy, memory_config=kept_memory_config(self.device, updated_xy))
            )

            x = qttnn.add(
                qttnn.multiply(index(updated_xy)[..., 0:1], self.pc_range[3] - self.pc_range[0]), self.pc_range[0]
            )
            y = qttnn.add(
                qttnn.multiply(index(updated_xy)[..., 1:2], self.pc_range[4] - self.pc_range[1]), self.pc_range[1]
            )
            z = qttnn.add(qttnn.multiply(updated_z, self.pc_range[5] - self.pc_range[2]), self.pc_range[2])

            tmp_out = qttnn.concat(
                # 0  # 1  # 2:4 untouched  # 4  # 5:10 untouched
                [x, y, index(tmp)[..., 2:4], z, index(tmp)[..., 5:]],
                dim=-1,
            )

            #     # TODO: check if using sigmoid
            outputs_coord = tmp_out
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
            ttnn.deallocate(reference)

        ttnn.deallocate(init_reference)
        ttnn.deallocate(inter_references)

        for lvl in range(map_hs.shape[0]):
            reference = map_init_reference if lvl == 0 else map_inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)

            # === Class Branch ===
            cls_input = index(map_hs)[lvl]  # shape: [bs * num_vec * pts_per_vec, c]
            cls_input = qttnn.reshape(cls_input, (bs, self.map_num_vec, self.map_num_pts_per_vec, -1))
            cls_input = qttnn.mean(cls_input, dim=2)  # shape: [bs, num_vec, c]

            cls_params = self.params.head.branches.map_cls_branches[str(lvl)]
            cls_tmp = cls_input
            for i in range(0, 5, 2):
                cls_tmp = qttnn.linear(
                    cls_tmp,
                    cls_params[str(i)].weight,
                    bias=cls_params[str(i)].bias,
                    memory_config=kept_memory_config(self.device, cls_tmp, cls_params[str(i)].weight.shape[-1]),
                )
                norm_key = f"{i+1}_norm"
                if norm_key in cls_params:
                    cls_tmp = qttnn.layer_norm(
                        cls_tmp, weight=cls_params[norm_key].weight, bias=cls_params[norm_key].bias
                    )
                if i < 4:
                    cls_tmp = qttnn.relu(cls_tmp)
            map_outputs_class = cls_tmp

            # === Regression Branch ===
            reg_params = self.params.head.branches.map_reg_branches[str(lvl)]
            reg_tmp = index(map_hs)[lvl]
            for i in range(3):  # 0,1,2
                reg_tmp = qttnn.linear(
                    reg_tmp,
                    reg_params[str(i)].weight,
                    bias=reg_params[str(i)].bias,
                    memory_config=kept_memory_config(self.device, reg_tmp, reg_params[str(i)].weight.shape[-1]),
                )
                if i < 2:
                    reg_tmp = qttnn.relu(reg_tmp)
            tmp = reg_tmp

            assert reference.shape[-1] == 2

            tmp_coord = qttnn.add(index(tmp)[..., 0:2], index(reference)[..., 0:2])
            tmp_coord = qttnn.sigmoid(tmp_coord)

            tmp_full = qttnn.concat([tmp_coord], dim=-1)
            map_outputs_coord, map_outputs_pts_coord = self.map_transform_box(tmp_full)
            map_outputs_coords_bev.append(
                qttnn.clone(
                    map_outputs_pts_coord,
                    memory_config=kept_memory_config(self.device, map_outputs_pts_coord),
                )
            )
            map_outputs_classes.append(map_outputs_class)
            map_outputs_coords.append(map_outputs_coord)
            map_outputs_pts_coords.append(map_outputs_pts_coord)

        ttnn.deallocate(map_init_reference)
        ttnn.deallocate(map_inter_references)

        if self.motion_decoder is not None:
            batch_size, num_agent = outputs_coords_bev[-1].shape[0], outputs_coords_bev[-1].shape[1]
            # motion_query
            motion_query = qttnn.permute(index(hs)[-1], (1, 0, 2))  # [A, B, D]
            mode_query = self.motion_mode_query.weight  # [fut_mode, D]

            motion_query = qttnn.add(
                qttnn.reshape(motion_query, (motion_query.shape[0], 1, motion_query.shape[1], motion_query.shape[2])),
                qttnn.reshape(mode_query, (1, mode_query.shape[0], 1, mode_query.shape[1])),
            )
            motion_query = qttnn.reshape(
                motion_query,
                (motion_query.shape[0] * motion_query.shape[1], motion_query.shape[2], motion_query.shape[3]),
            )
            if self.use_pe:
                motion_coords = outputs_coords_bev[-1]  # [B, A, 2]
                motion_pos = self.pos_mlp_sa(
                    motion_coords, self.params.head.pos_mlp_sa.weight, bias=self.params.head.pos_mlp_sa.bias
                )  # [B, A, D]
                motion_pos = qttnn.unsqueeze(motion_pos, 2)
                motion_pos = qttnn.repeat(motion_pos, (1, 1, self.fut_mode, 1))
                motion_pos = qttnn.reshape(
                    motion_pos, (motion_pos.shape[0], motion_pos.shape[1] * motion_pos.shape[2], motion_pos.shape[3])
                )
                motion_pos = qttnn.permute(motion_pos, (1, 0, 2))  # [M, B, D]
            else:
                motion_pos = None

            if self.motion_det_score is not None:
                motion_score = outputs_classes[-1]
                max_motion_score = index(qttnn.max(max_motion_score, dim=-1))[0]
                # [B, A]
                invalid_motion_idx = qttnn.lt(max_motion_score, self.motion_det_score)
                invalid_motion_idx = qttnn.unsqueeze(invalid_motion_idx, 2)
                invalid_motion_idx = qttnn.repeat(invalid_motion_idx, (1, 1, self.fut_mode))
                invalid_motion_idx = qttnn.reshape(
                    invalid_motion_idx,
                    (
                        invalid_motion_idx.shape[0],
                        invalid_motion_idx.shape[1] * invalid_motion_idx.shape[2],
                        invalid_motion_idx.shape[3],
                    ),
                )
            else:
                invalid_motion_idx = None
            ttnn.deallocate(hs)
            motion_hs = self.motion_decoder(
                query=motion_query,
                key=motion_query,
                value=motion_query,
                query_pos=motion_pos,
                key_pos=motion_pos,
                key_padding_mask=invalid_motion_idx,
            )

            if self.motion_map_decoder is not None:
                motion_coords = outputs_coords_bev[-1]  # [B, A, 2]
                motion_coords = qttnn.unsqueeze(motion_coords, 2)
                motion_coords = qttnn.repeat(motion_coords, (1, 1, self.fut_mode, 1))
                motion_coords = qttnn.reshape(
                    motion_coords,
                    (motion_coords.shape[0], motion_coords.shape[1] * motion_coords.shape[2], motion_coords.shape[3]),
                )
                map_query = qttnn.reshape(
                    index(map_hs)[-1], (batch_size, self.map_num_vec, self.map_num_pts_per_vec, -1)
                )
                # [B, P, pts, D] -> [B, P, D]
                map_query = self.lane_encoder(map_query)
                map_score = map_outputs_classes[-1]
                map_pos = map_outputs_coords_bev[-1]

                map_query, map_pos, key_padding_mask = self.select_and_pad_pred_map(
                    motion_coords,
                    map_query,
                    map_score,
                    map_pos,
                    map_thresh=self.map_thresh,
                    dis_thresh=self.dis_thresh,
                    pe_normalization=self.pe_normalization,
                    use_fix_pad=True,
                )

                map_query = qttnn.permute(map_query, (1, 0, 2))  # [P, B*M, D]
                ca_motion_query = qttnn.permute(motion_hs, (1, 0, 2))
                ca_motion_query = qttnn.reshape(
                    ca_motion_query, (ca_motion_query.shape[0] * ca_motion_query.shape[1], ca_motion_query.shape[2])
                )
                ca_motion_query = qttnn.unsqueeze(ca_motion_query, 0)

                if self.use_pe:
                    num_query, batch = ca_motion_query.shape[0], ca_motion_query.shape[1]
                    motion_pos = self._const_zeros((num_query, batch, 2), layout=ttnn.TILE_LAYOUT)
                    motion_pos = self.pos_mlp(
                        motion_pos, self.params.head.pos_mlp.weight, bias=self.params.head.pos_mlp.bias
                    )
                    map_pos = qttnn.permute(map_pos, (1, 0, 2))
                    map_pos = self.pos_mlp(map_pos, self.params.head.pos_mlp.weight, bias=self.params.head.pos_mlp.bias)
                else:
                    motion_pos, map_pos = None, None

                ca_motion_query = self.motion_map_decoder(
                    query=ca_motion_query,
                    key=map_query,
                    value=map_query,
                    query_pos=motion_pos,
                    key_pos=map_pos,
                    key_padding_mask=key_padding_mask,
                )
            else:
                ca_motion_query = qttnn.permute(motion_hs, (1, 0, 2))
                ca_motion_query = qttnn.reshape(
                    ca_motion_query, ca_motion_query.shape[0] * ca_motion_query.shape[1], ca_motion_query.shape[2]
                )
                ca_motion_query = qttnn.unsqueeze(ca_motion_query, 0)

            batch_size = outputs_coords_bev[-1].shape[0]
            motion_hs = qttnn.permute(motion_hs, (1, 0, 2))
            B, S, D = motion_hs.shape
            motion_hs = qttnn.reshape(motion_hs, (B, num_agent, self.fut_mode, D))  # [B, A, T, D]
            ca_motion_query = qttnn.reshape(ca_motion_query, (batch_size, num_agent, self.fut_mode, -1))  # [B, A, T, D]

            # [B, A, fut_mode, 2D]  #0.99
            motion_hs = qttnn.concat([motion_hs, ca_motion_query], dim=-1)
        else:
            raise NotImplementedError("Not implement yet")

        traj_branch_params = self.params.head.branches.traj_branches["0"]
        motion_h = motion_hs
        for i in range(3):  # 0,1,2
            motion_h = qttnn.linear(
                motion_h,
                traj_branch_params[str(i)].weight,
                bias=traj_branch_params[str(i)].bias,
                memory_config=kept_memory_config(self.device, motion_h, traj_branch_params[str(i)].weight.shape[-1]),
            )
            if i < 2:
                motion_h = qttnn.relu(motion_h)
        outputs_traj = motion_h
        outputs_trajs.append(outputs_traj)
        cls_tmp = motion_hs
        traj_cls_params = self.params.head.traj_cls_branches["0"]
        for i in range(0, 5, 2):
            cls_tmp = qttnn.linear(
                cls_tmp,
                traj_cls_params[str(i)].weight,
                bias=traj_cls_params[str(i)].bias,
                memory_config=kept_memory_config(self.device, cls_tmp, traj_cls_params[str(i)].weight.shape[-1]),
            )
            norm_key = f"{i+1}_norm"
            if norm_key in traj_cls_params:
                cls_tmp = qttnn.layer_norm(
                    cls_tmp, weight=traj_cls_params[norm_key].weight, bias=traj_cls_params[norm_key].bias
                )
            if i < 4:
                cls_tmp = qttnn.relu(cls_tmp)
        outputs_traj_class = cls_tmp
        outputs_trajs_classes.append(qttnn.squeeze(outputs_traj_class, -1))
        batch, num_agent = motion_hs.shape[0], motion_hs.shape[1]

        map_outputs_classes = qttnn.stack(map_outputs_classes, dim=0)
        map_outputs_coords = qttnn.stack(map_outputs_coords, dim=0)
        map_outputs_pts_coords = qttnn.stack(map_outputs_pts_coords, dim=0)

        outputs_classes = qttnn.stack(outputs_classes, dim=0)
        outputs_coords = qttnn.stack(outputs_coords, dim=0)
        outputs_trajs = qttnn.stack(outputs_trajs, dim=0)
        outputs_trajs_classes = qttnn.stack(outputs_trajs_classes, dim=0)

        # planning
        batch, num_agent = motion_hs.shape[0], motion_hs.shape[1]
        if self.ego_his_encoder is not None:
            ego_his_feats = self.ego_his_encoder(ego_his_trajs)  # [B, 1, dim]
        else:
            ego_his_feats = qttnn.unsqueeze(self.params.head.ego_query.weight, 0)
            ego_his_feats = qttnn.repeat(ego_his_feats, (batch, 1, 1))
        # # Interaction
        ego_query = ego_his_feats
        ego_pos = self._const_zeros((batch, 1, 2), layout=ttnn.TILE_LAYOUT)
        ego_pos_emb = qttnn.linear(
            ego_pos, self.params.head.ego_agent_pos_mlp.weight, bias=self.params.head.ego_agent_pos_mlp.bias
        )  # 0.9999987105141137
        agent_conf = index(outputs_classes)[-1]
        agent_query = qttnn.reshape(motion_hs, (batch, num_agent, -1))
        cls_tmp = agent_query
        agent_fus_mlp_params = self.params.head.branches.agent_fus_mlp
        for i in range(4):
            if i in [0, 3]:  # Linear layers
                layer_params = agent_fus_mlp_params[str(i)]["0"]
                cls_tmp = qttnn.linear(
                    cls_tmp,
                    layer_params["weight"],
                    bias=layer_params["bias"],
                    memory_config=kept_memory_config(self.device, cls_tmp, layer_params["weight"].shape[-1]),
                )
            elif i == 1:  # LayerNorm
                norm_params = agent_fus_mlp_params[str(i)]["0_norm"]
                cls_tmp = qttnn.layer_norm(
                    cls_tmp,
                    weight=norm_params["weight"],
                    bias=norm_params["bias"],
                )
            elif i == 2:  # ReLU (no params)
                cls_tmp = qttnn.relu(cls_tmp)
        agent_query = cls_tmp
        agent_pos = outputs_coords_bev[-1]

        agent_query, agent_pos, agent_mask = self.select_and_pad_query(
            agent_query, agent_pos, agent_conf, score_thresh=self.query_thresh, use_fix_pad=self.query_use_fix_pad
        )

        agent_pos = qttnn.to_layout(agent_pos, ttnn.TILE_LAYOUT)
        agent_pos_emb = self.ego_agent_pos_mlp(
            agent_pos, self.params.head.ego_agent_pos_mlp.weight, bias=self.params.head.ego_agent_pos_mlp.bias
        )
        # ego <-> agent interaction
        ego_agent_query = self.ego_agent_decoder(
            query=qttnn.permute(ego_query, (1, 0, 2)),
            key=qttnn.permute(agent_query, (1, 0, 2)),
            value=qttnn.permute(agent_query, (1, 0, 2)),
            query_pos=qttnn.permute(ego_pos_emb, (1, 0, 2)),
            key_pos=qttnn.permute(agent_pos_emb, (1, 0, 2)),
            key_padding_mask=agent_mask,
        )

        # # ego <-> map interaction
        ego_pos = self._const_zeros((batch, 1, 2), layout=ttnn.TILE_LAYOUT)
        ego_pos_emb = self.ego_map_pos_mlp(
            ego_pos,
            self.params.head.ego_map_pos_mlp.weight,
            bias=self.params.head.ego_map_pos_mlp.bias,
            memory_config=kept_memory_config(self.device, ego_pos, self.params.head.ego_map_pos_mlp.weight.shape[-1]),
        )
        map_query = index(map_hs)[-1]
        ttnn.deallocate(map_hs)
        map_query = qttnn.reshape(map_query, (batch_size, self.map_num_vec, self.map_num_pts_per_vec, -1))
        map_query = self.lane_encoder(map_query)  # [B, P, pts, D] -> [B, P, D]
        map_query = qttnn.unsqueeze(map_query, 0)
        map_conf = index(map_outputs_classes)[-1]
        map_pos = map_outputs_coords_bev[-1]
        # # use the most close pts pos in each map inst as the inst's pos
        batch, num_map = map_pos.shape[0], map_pos.shape[1]
        x = index(map_pos)[:, :, :, 0]
        y = index(map_pos)[:, :, :, 1]
        x_sq = qttnn.pow(x, 2)
        y_sq = qttnn.pow(y, 2)
        result = qttnn.add(x_sq, y_sq)
        map_dis = qttnn.sqrt(result)
        map_dis = qttnn.to_layout(map_dis, ttnn.ROW_MAJOR_LAYOUT)
        min_map_pos_idx = qttnn.argmax(qttnn.multiply(map_dis, -1), dim=-1)  # [B, num_map]
        min_map_pos_idx = qttnn.reshape(min_map_pos_idx, [-1])  # [B*num_map]
        # Device-side gather via ttnn.embedding (same pattern as Step 1 in
        # select_and_pad_pred_map, commit cd355a3e19e). Replaces the prior
        # to_torch + torch advanced indexing + from_torch chain. Flatten
        # map_pos into an (B*num_map*num_pts, 2) embedding table and look
        # up by linearized indices = arange(B*num_map) * num_pts + per-row
        # point index.
        num_pts = map_pos.shape[2]
        coord_dim = map_pos.shape[3]
        table = qttnn.reshape(map_pos, [batch * num_map * num_pts, coord_dim])
        base = self._arange_base(batch * num_map, num_pts)
        linearized_idx = qttnn.add(base, min_map_pos_idx)
        min_map_pos = qttnn.embedding(linearized_idx, table, layout=ttnn.TILE_LAYOUT)  # [B*num_map, 2]
        min_map_pos = qttnn.reshape(min_map_pos, (batch, num_map, coord_dim))  # [B, num_map, 2]
        map_query, map_pos, map_mask = self.select_and_pad_query(
            map_query, min_map_pos, map_conf, score_thresh=self.query_thresh, use_fix_pad=self.query_use_fix_pad
        )

        map_pos = qttnn.to_layout(map_pos, ttnn.TILE_LAYOUT)
        map_pos_emb = self.ego_map_pos_mlp(
            map_pos,
            self.params.head.ego_map_pos_mlp.weight,
            bias=self.params.head.ego_map_pos_mlp.bias,
            memory_config=kept_memory_config(self.device, map_pos, self.params.head.ego_map_pos_mlp.weight.shape[-1]),
        )
        ego_map_query = self.ego_map_decoder(
            query=ego_agent_query,
            key=qttnn.permute(map_query, (1, 0, 2)),
            value=qttnn.permute(map_query, (1, 0, 2)),
            query_pos=qttnn.permute(ego_pos_emb, (1, 0, 2)),
            key_pos=qttnn.permute(map_pos_emb, (1, 0, 2)),
            key_padding_mask=map_mask,
        )

        if self.ego_his_encoder is not None and self.ego_lcf_feat_idx is not None:
            ego_feats = qttnn.concat(
                [
                    ego_his_feats,
                    qttnn.permute(ego_map_query, (1, 0, 2)),
                    index(qttnn.squeeze(ego_lcf_feat, 1))[..., self.ego_lcf_feat_idx],
                ],
                dim=-1,
            )  # [B, 1, 2D+2]
        elif self.ego_his_encoder is not None and self.ego_lcf_feat_idx is None:
            ego_feats = qttnn.concat([ego_his_feats, qttnn.permute(ego_map_query, (1, 0, 2))], dim=-1)  # [B, 1, 2D]
        elif self.ego_his_encoder is None and self.ego_lcf_feat_idx is not None:
            ego_feats = qttnn.concat(
                [
                    qttnn.permute(ego_agent_query, (1, 0, 2)),
                    qttnn.permute(ego_map_query, (1, 0, 2)),
                    index(qttnn.squeeze(ego_lcf_feat, 1))[..., self.ego_lcf_feat_idx],
                ],
                dim=-1,
            )
        if self.ego_his_encoder is None and self.ego_lcf_feat_idx is None:
            ego_feats = qttnn.concat(
                [
                    qttnn.permute(ego_agent_query, (1, 0, 2)),
                    qttnn.permute(ego_map_query, (1, 0, 2)),
                ],
                dim=-1,
            )
        # # Ego prediction
        ego_fut_decoder_params = self.params.head.branches.ego_fut_decoder
        cls_tmp = ego_feats
        for i in range(5):
            if i in [0, 2, 4]:  # Linear layers
                layer_params = ego_fut_decoder_params[str(i)]["0"]
                cls_tmp = qttnn.linear(
                    cls_tmp,
                    layer_params["weight"],
                    bias=layer_params["bias"],
                    memory_config=kept_memory_config(self.device, cls_tmp, layer_params["weight"].shape[-1]),
                )
            elif i in [1, 3]:  # ReLU layers
                cls_tmp = qttnn.relu(cls_tmp)
        outputs_ego_trajs = cls_tmp
        outputs_ego_trajs = qttnn.reshape(
            outputs_ego_trajs, (outputs_ego_trajs.shape[0], self.ego_fut_mode, self.fut_ts, 2)
        )
        outs = {
            "bev_embed": bev_embed,
            "all_cls_scores": outputs_classes,
            "all_bbox_preds": outputs_coords,
            "all_traj_preds": qttnn.repeat(outputs_trajs, (outputs_coords.shape[0], 1, 1, 1, 1)),
            "all_traj_cls_scores": qttnn.repeat(outputs_trajs_classes, (outputs_coords.shape[0], 1, 1, 1)),
            "map_all_cls_scores": map_outputs_classes,
            "map_all_bbox_preds": map_outputs_coords,
            "map_all_pts_preds": map_outputs_pts_coords,
            "enc_cls_scores": None,
            "enc_bbox_preds": None,
            "map_enc_cls_scores": None,
            "map_enc_bbox_preds": None,
            "map_enc_pts_preds": None,
            "ego_fut_preds": outputs_ego_trajs,
        }

        return outs

    def map_transform_box(self, pts, y_first=False):
        pts_reshape = qttnn.reshape(pts, (pts.shape[0], self.map_num_vec, self.map_num_pts_per_vec, 2))
        pts_y = index(pts_reshape)[:, :, :, 0] if y_first else index(pts_reshape)[:, :, :, 1]
        pts_x = index(pts_reshape)[:, :, :, 1] if y_first else index(pts_reshape)[:, :, :, 0]
        if self.map_transform_method == "minmax":
            # import pdb;pdb.set_trace()

            xmin = index(qttnn.min(pts_x, dim=2, keepdim=True))[0]
            xmax = index(qttnn.max(pts_x, dim=2, keepdim=True))[0]
            ymin = index(qttnn.min(pts_y, dim=2, keepdim=True))[0]
            ymax = index(qttnn.max(pts_y, dim=2, keepdim=True))[0]
            bbox = qttnn.concat(
                [xmin, ymin, xmax, ymax], dim=-1, memory_config=kept_memory_config(self.device, xmin, 4)
            )
            bbox = bbox_xyxy_to_cxcywh(bbox)
        else:
            raise NotImplementedError
        return bbox, pts_reshape

    def detect(self, preds_dicts):
        """The coders on the head's device outputs: the top detections and map elements, decoded
        and with their validity, as fixed-size device tensors."""
        det = self.det_coder(
            preds_dicts["all_cls_scores"], preds_dicts["all_bbox_preds"], preds_dicts["all_traj_preds"]
        )
        map_det = self.map_coder(
            preds_dicts["map_all_cls_scores"], preds_dicts["map_all_bbox_preds"], preds_dicts["map_all_pts_preds"]
        )
        return det, map_det

    def compact(self, detected):
        """detect()'s tensors to one sample's valid detections and map elements on the host."""
        (scores, labels, _, boxes, trajs, valid), (map_scores, map_labels, _, map_boxes, map_pts, map_valid) = detected
        preds = compact_detections(scores, labels, boxes, trajs, valid, self.fut_mode)
        map_preds = compact_map(map_scores, map_labels, map_boxes, map_pts, map_valid)
        bboxes = LiDARInstance3DBoxes(preds["bboxes"], preds["bboxes"].shape[-1])
        return [
            bboxes,
            preds["scores"],
            preds["labels"],
            preds["trajs"],
            map_preds["map_bboxes"],
            map_preds["map_scores"],
            map_preds["map_labels"],
            map_preds["map_pts"],
        ]

    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """The head's device outputs to each sample's detections and map elements on the host.

        Selection and decoding run on device; only the valid entries are read back.
        """
        return [self.compact(self.detect(preds_dicts))]

    def select_and_pad_pred_map(
        self,
        motion_pos,
        map_query,
        map_score,
        map_pos,
        map_thresh=0.5,
        dis_thresh=None,
        pe_normalization=True,
        use_fix_pad=False,
    ):
        """The map vectors every motion query attends to, with their key padding mask.

        The reference keeps the vectors above map_thresh, compacts them and pads to the batch's
        largest count, a data-dependent shape. Masked keys get zero attention weight and the
        keys' order does not matter, so keeping all map_num_vec vectors and masking the ones
        below map_thresh gives the same attention at a fixed shape, all on device.
        """
        map_query = qttnn.unsqueeze(map_query, 0)
        batch, num_map = map_pos.shape[0], map_pos.shape[1]
        map_pos = qttnn.to_layout(map_pos, ttnn.TILE_LAYOUT)
        map_score = qttnn.to_layout(map_score, ttnn.TILE_LAYOUT)
        x = index(map_pos)[:, :, :, 0]
        y = index(map_pos)[:, :, :, 1]
        x_sq = qttnn.pow(x, 2)
        y_sq = qttnn.pow(y, 2)
        result = qttnn.add(x_sq, y_sq)
        map_dis = qttnn.sqrt(result)
        map_dis = qttnn.to_layout(map_dis, ttnn.ROW_MAJOR_LAYOUT)
        min_map_pos_idx = qttnn.argmax(qttnn.multiply(map_dis, -1), dim=-1)  # [B, num_map]
        min_map_pos_idx = qttnn.reshape(min_map_pos_idx, [-1])  # [B*num_map]
        # Device-side gather via ttnn.embedding (avoids the prior to_torch +
        # torch advanced indexing + from_torch host roundtrip). Flatten map_pos
        # into an (B*num_map*num_pts, 2) "embedding table" and look up by
        # linearized indices = (row_offset * num_pts) + per-row point index.
        num_pts = map_pos.shape[2]
        coord_dim = map_pos.shape[3]
        table = qttnn.reshape(map_pos, [batch * num_map * num_pts, coord_dim])
        base = self._arange_base(batch * num_map, num_pts)
        linearized_idx = qttnn.add(base, min_map_pos_idx)
        min_map_pos = qttnn.embedding(linearized_idx, table, layout=ttnn.TILE_LAYOUT)  # [B*num_map, 2]
        min_map_pos = qttnn.reshape(min_map_pos, (batch, num_map, coord_dim))  # [B, num_map, 2]

        map_score = qttnn.sigmoid(map_score)
        map_max_score = index(qttnn.max(map_score, dim=-1))[0]
        map_max_score = qttnn.unsqueeze(map_max_score, 0)
        assert map_max_score.shape[0] == 1, "the map selection is built for bs=1"
        selected_map_query = qttnn.reshape(map_query, (batch, num_map, map_query.shape[-1]))
        selected_map_pos = min_map_pos
        selected_padding_mask = qttnn.le(map_max_score, map_thresh)  # [B, num_map], 1 = masked

        # generate different pe for map vectors for each agent
        num_agent = motion_pos.shape[1]

        def per_agent(tensor):
            # One copy per agent: on a small grid these outgrow L1.
            return interleaved_memory_config(self.device, num_agent * math.prod(list(tensor.padded_shape)))

        selected_map_query = qttnn.unsqueeze(selected_map_query, 1)
        selected_map_query = qttnn.repeat(
            selected_map_query, [1, num_agent, 1, 1], memory_config=per_agent(selected_map_query)
        )

        selected_map_pos = qttnn.unsqueeze(selected_map_pos, 1)
        selected_map_pos = qttnn.repeat(
            selected_map_pos, [1, num_agent, 1, 1], memory_config=per_agent(selected_map_pos)
        )

        selected_padding_mask = qttnn.unsqueeze(selected_padding_mask, 1)
        selected_padding_mask = qttnn.repeat(
            selected_padding_mask, [1, num_agent, 1], memory_config=per_agent(selected_padding_mask)
        )

        # move lane to per-car coords system
        B, A, D = motion_pos.shape  # Get the original shape
        motion_pos = qttnn.reshape(qttnn.to_layout(motion_pos, ttnn.ROW_MAJOR_LAYOUT), (B, A, 1, D))
        # Tiled, each agent's map points and its own position pad to whole tiles, which a small grid's
        # L1 cannot hold.
        tiled = interleaved_memory_config(
            self.device,
            math.prod(list(selected_map_pos.shape)[:-2])
            * ttnn.core.roundup(selected_map_pos.shape[-2], ttnn.TILE_SIZE)
            * ttnn.TILE_SIZE,
        )
        selected_map_pos = qttnn.to_layout(selected_map_pos, layout=ttnn.TILE_LAYOUT, memory_config=tiled)
        motion_pos = qttnn.to_layout(
            motion_pos,
            layout=ttnn.TILE_LAYOUT,
            memory_config=interleaved_memory_config(self.device, B * A * ttnn.TILE_SIZE * ttnn.TILE_SIZE),
        )
        selected_map_dist = qttnn.subtract(selected_map_pos, motion_pos)  # [B, A, max_P, 2]
        if pe_normalization:
            selected_map_pos = qttnn.subtract(selected_map_pos, motion_pos)  # [B, A, max_P, 2]

        # filter far map inst for each agent
        x = index(selected_map_dist)[:, :, :, 0]
        y = index(selected_map_dist)[:, :, :, 1]
        x_sq = qttnn.pow(x, 2)
        y_sq = qttnn.pow(y, 2)
        result = qttnn.add(x_sq, y_sq)
        map_dis = qttnn.sqrt(result)
        valid_map_inst = qttnn.le(map_dis, dis_thresh)  # [B, A, max_P]
        invalid_map_inst = qttnn.eq(valid_map_inst, 0)
        selected_padding_mask = qttnn.add(selected_padding_mask, invalid_map_inst)
        B, N, P, D = selected_map_query.shape
        selected_map_query = qttnn.reshape(selected_map_query, (N, P, D))  # [1800, 3, 256]
        selected_map_pos = qttnn.reshape(selected_map_pos, (N, P, 2))  # [1800, 3, 2]
        selected_padding_mask = qttnn.reshape(selected_padding_mask, (N, P))  # [1800, 3]

        num_batch = selected_padding_mask.shape[0]
        feat_dim = selected_map_query.shape[-1]
        if use_fix_pad:
            pad_map_query = self._const_zeros((num_batch, 1, feat_dim), layout=ttnn.TILE_LAYOUT)
            pad_map_pos = self._const_ones((num_batch, 1, 2), layout=ttnn.TILE_LAYOUT)
            pad_lane_mask = self._const_zeros((num_batch, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

            selected_map_query = qttnn.concat([selected_map_query, pad_map_query], dim=1)
            selected_map_pos = qttnn.concat([selected_map_pos, pad_map_pos], dim=1)
            # A tiled concat along an unaligned width retilizes, which a small grid cannot split; the
            # attention takes the mask row major.
            selected_padding_mask = qttnn.concat(
                [
                    qttnn.to_layout(selected_padding_mask, ttnn.ROW_MAJOR_LAYOUT),
                    qttnn.to_layout(pad_lane_mask, ttnn.ROW_MAJOR_LAYOUT),
                ],
                dim=1,
            )

        return selected_map_query, selected_map_pos, selected_padding_mask

    def select_and_pad_query(self, query, query_pos, query_score, score_thresh=0.5, use_fix_pad=True):
        """query (B, Q, D) with its key padding mask (B, Q), 1 where the score is not above score_thresh.

        As in select_and_pad_pred_map, masking the queries instead of compacting them gives
        the reference's attention at a fixed shape.
        """
        query_score = qttnn.to_layout(query_score, layout=ttnn.TILE_LAYOUT)
        query_score = qttnn.sigmoid(query_score)
        query_score = qttnn.to_layout(query_score, layout=ttnn.ROW_MAJOR_LAYOUT)
        query_score = qttnn.add(query_score, 0.0, dtype=ttnn.float32)
        query_score = index(qttnn.max(query_score, dim=-1))[0]
        query_score = qttnn.unsqueeze(query_score, 0)
        assert query_score.shape[0] == 1, "the query selection is built for bs=1"
        padding_mask = qttnn.le(query_score, score_thresh)
        if use_fix_pad:
            # An always-valid slot, so a query with every key masked still has one to attend to.
            dim = query.shape[-1]
            query = qttnn.concat([query, self._const_zeros((1, 1, dim), layout=ttnn.TILE_LAYOUT)], dim=1)
            query_pos = qttnn.concat([query_pos, self._const_ones((1, 1, 2), layout=ttnn.TILE_LAYOUT)], dim=1)
            padding_mask = qttnn.concat(
                [
                    qttnn.typecast(qttnn.to_layout(padding_mask, ttnn.TILE_LAYOUT), ttnn.bfloat16),
                    self._const_zeros((1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                ],
                dim=1,
            )
        return query, query_pos, padding_mask
