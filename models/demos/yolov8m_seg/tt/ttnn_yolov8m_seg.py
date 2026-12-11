# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""YOLOv8m-seg on TT-NN.

Backbone, neck and Detect head are the YOLOv8m detection implementation (with all of its
Blackhole optimizations); only the Segment-specific parts are added here:

* ``cv4`` — per-level mask-coefficient branch (Conv3x3 -> Conv3x3 -> Conv2d1x1, nm=32),
  structurally identical to the Detect ``cv2``/``cv3`` branches, so it reuses ``TtDetectCv2``.
* ``proto`` — Proto(c1=192, c_=192, c2=32): Conv3x3 -> ConvTranspose2d(2, 2) -> Conv3x3 -> Conv1x1,
  producing 32 mask prototypes at 160x160 (for 640x640 input).

Output matches Ultralytics ``Segment`` in eval mode:
``[cat(detect[1, 84, A], mc[1, 32, A]) -> [1, 116, A], [detect_feats, mc, proto]]``
where ``proto`` is NHWC-flattened ``[1, 1, 160*160, 32]`` (reshape/permute on host).
"""

import models.demos.yolov8m.tt.ttnn_yolov8m as v8m
import ttnn
from models.demos.yolov8m.tt.ttnn_yolov8m import DETECT_CH, TtConv, TtDetectCv2, TtDetectionModel

NUM_MASKS = 32  # nm
PROTO_CH = 192  # npr for yolov8m-seg (256 * width 0.75)
MASK_COEF_CH = 48  # c4 = max(ch[0] // 4, nm) = max(192 // 4, 32)


def _high_precision(conv, math_fidelity=ttnn.MathFidelity.HiFi2):
    """bf16 weights/activations + higher math fidelity for the mask path.

    Masks are sigmoid(mc @ proto), so small errors in proto/mc show up directly in mask edges;
    LoFi + bf8 (fine for the box/cls path) gives proto PCC ~0.987.
    """
    conv.conv_config.weights_dtype = ttnn.bfloat16
    conv.output_dtype = ttnn.bfloat16
    conv.compute_config = ttnn.init_device_compute_kernel_config(
        conv.device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )
    return conv


class TtConvTranspose:
    """ConvTranspose2d (no BN, no activation) — the Proto 2x upsample."""

    def __init__(self, device, parameters, path, in_channels, out_channels, kernel_size=2, stride=2, batch_size=1):
        self.device = device
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.batch_size = batch_size
        self.weights, self.bias = parameters[path]
        self.conv_config = ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            deallocate_activation=True,
            enable_act_double_buffer=True,
            output_layout=ttnn.TILE_LAYOUT,
            act_block_h_override=32,
        )
        self.compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

    def __call__(self, x, input_height, input_width):
        x, [out_h, out_w], [self.weights, self.bias] = ttnn.conv_transpose2d(
            input_tensor=x,
            weight_tensor=self.weights,
            bias_tensor=self.bias,
            device=self.device,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            input_height=input_height,
            input_width=input_width,
            batch_size=self.batch_size,
            kernel_size=(self.kernel_size, self.kernel_size),
            stride=(self.stride, self.stride),
            padding=(0, 0),
            output_padding=(0, 0),
            dilation=(1, 1),
            groups=1,
            conv_config=self.conv_config,
            compute_config=self.compute_config,
            return_output_dim=True,
            return_weights_and_bias=True,
            mirror_kernel=True,
            dtype=ttnn.bfloat16,
        )
        return x, out_h, out_w


class TtProto:
    def __init__(self, device, parameters, path, c1=PROTO_CH, c_=PROTO_CH, c2=NUM_MASKS, batch_size=1):
        self.cv1 = TtConv(device, parameters, f"{path}.cv1", input_params=[3, 1, 1, c_, c1])
        self.upsample = TtConvTranspose(device, parameters, f"{path}.upsample", c_, c_, batch_size=batch_size)
        # 160x160x192 3x3 conv: cap the im2col activation block so its CBs fit next to the live neck outputs.
        self.cv2 = TtConv(
            device, parameters, f"{path}.cv2", input_params=[3, 1, 1, c_, c_], act_block_h=True, act_blocks=32
        )
        self.cv3 = TtConv(device, parameters, f"{path}.cv3", input_params=[1, 1, 0, c2, c_])
        for conv in (self.cv1, self.cv2, self.cv3):
            _high_precision(conv)

    def __call__(self, x):
        x, h, w = self.cv1(x)
        x, h, w = self.upsample(x, h, w)
        x, h, w = self.cv2(x)
        x, h, w = self.cv3(x)
        x = ttnn.sharded_to_interleaved(x, v8m._DETECT_MEM_CONFIG)
        return x


class TtSegmentHead:
    """Segment-only additions on top of Detect: proto + mask-coefficient (cv4) branches."""

    def __init__(self, device, parameters, path, ch=DETECT_CH, nm=NUM_MASKS, batch_size=1):
        self.nm = nm
        self.proto = TtProto(device, parameters, f"{path}.proto", c1=ch[0], batch_size=batch_size)
        c4 = max(ch[0] // 4, nm)
        self.cv4 = [
            TtDetectCv2(
                device,
                parameters,
                f"{path}.cv4.{i}",
                input_params=[[3, 1, 1, c4, ch[i]], [3, 1, 1, c4, c4], [1, 1, 0, nm, c4]],
            )
            for i in range(len(ch))
        ]
        for branch in self.cv4:
            for conv in (branch.conv0, branch.conv1, branch.conv2):
                _high_precision(conv)

    def __call__(self, x):
        p = self.proto(x[0])
        mc = []
        for i, branch in enumerate(self.cv4):
            m, _, _ = branch(x[i])
            mc.append(ttnn.reshape(m, (m.shape[0], -1, self.nm), memory_config=v8m._DETECT_MEM_CONFIG))
        mc = ttnn.concat(mc, 1, memory_config=v8m._DETECT_MEM_CONFIG)  # [B, A, nm]
        mc = ttnn.permute(mc, (0, 2, 1), memory_config=v8m._DETECT_MEM_CONFIG)  # [B, nm, A]
        return mc, p


class TtSegmentationModel(TtDetectionModel):
    def __init__(self, device, parameters, res=(640, 640), batch_size=1, reg_max=16):
        super().__init__(device, parameters, res=res, batch_size=batch_size, reg_max=reg_max)
        self.segment_22 = TtSegmentHead(device, parameters, "model.22", batch_size=batch_size)

    def __call__(self, x):
        feats = self.forward_features(x)
        # Segment branches first: Detect rewrites its input list in place.
        mc, p = self.segment_22(feats)
        y, detect_feats = self.detect_22(feats, nc=80, ch=DETECT_CH, reg_max=self.reg_max)
        y = ttnn.concat((y, mc), dim=1, memory_config=v8m._DETECT_MEM_CONFIG)  # [B, 84 + nm, A]
        return [y, [detect_feats, mc, p]]


class TtYolov8mSegModel:
    def __init__(self, device, parameters, res=(640, 640), batch_size=1):
        assert res == (640, 640), "YOLOv8m-seg is only supported at 640x640"
        self.device = device
        self.parameters = parameters
        self.res = res
        self.detection_model = TtSegmentationModel(device, parameters, res, batch_size)

    def __call__(self, x):
        return self.detection_model(x)


def proto_to_nchw(proto_torch, batch_size, res=(640, 640)):
    """Host-side: [B, 1, (H/4)*(W/4), nm] NHWC-flat -> [B, nm, H/4, W/4]."""
    h, w = res[0] // 4, res[1] // 4
    return proto_torch.reshape(batch_size, h, w, -1).permute(0, 3, 1, 2)
