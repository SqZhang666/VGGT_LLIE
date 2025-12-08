# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


# Inspired by https://github.com/DepthAnything/Depth-Anything-V2


import os
from typing import List, Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
# 从相对路径导入自定义模块
from .head_act import activate_head  # 用于激活预测结果和置信度
from .utils import create_uv_grid, position_grid_to_embed  # 用于生成和处理位置嵌入


class ContextBlock(nn.Module):

    def __init__(self, n_feat, bias=False):
        super(ContextBlock, self).__init__()

        self.conv_mask = nn.Conv2d(n_feat, 1, kernel_size=1, bias=bias)
        self.softmax = nn.Softmax(dim=2)

        self.channel_add_conv = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias),
            nn.LeakyReLU(0.2),
            nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias)
        )

    def modeling(self, x):
        batch, channel, height, width = x.size()
        input_x = x
        # [N, C, H * W]
        input_x = input_x.view(batch, channel, height * width)
        # [N, 1, C, H * W]
        input_x = input_x.unsqueeze(1)
        # [N, 1, H, W]
        context_mask = self.conv_mask(x)
        # [N, 1, H * W]
        context_mask = context_mask.view(batch, 1, height * width)
        # [N, 1, H * W]
        context_mask = self.softmax(context_mask)
        # [N, 1, H * W, 1]
        context_mask = context_mask.unsqueeze(3)
        # [N, 1, C, 1]
        context = torch.matmul(input_x, context_mask)
        # [N, C, 1, 1]
        context = context.view(batch, channel, 1, 1)

        return context

    def forward(self, x):
        # [N, C, 1, 1]
        context = self.modeling(x)

        # [N, C, 1, 1]
        channel_add_term = self.channel_add_conv(context)
        x = x + channel_add_term

        return x


##########################################################################
### --------- Residual Context Block (RCB) ----------
class RCB(nn.Module):
    def __init__(self, n_feat, kernel_size=3, reduction=8, bias=False, groups=1):
        super(RCB, self).__init__()

        act = nn.LeakyReLU(0.2)

        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, kernel_size=3, stride=1, padding=1, bias=bias, groups=groups),
            act,
            nn.Conv2d(n_feat, n_feat, kernel_size=3, stride=1, padding=1, bias=bias, groups=groups)
        )

        self.act = act

        self.gcnet = ContextBlock(n_feat, bias=bias)

    def forward(self, x):
        res = self.body(x)
        res = self.act(self.gcnet(res))
        res += x
        return res

class EN_head(nn.Module):
    """
        用于密集预测任务的 DPT 头（DPT Head）。

        本实现遵循《Vision Transformers for Dense Prediction》（视觉Transformer用于密集预测）
        一文中描述的网络架构（论文链接：https://arxiv.org/abs/2103.13413）。该DPT头接收视觉Transformer
        骨干网络输出的特征，通过融合多尺度特征生成密集预测结果。

        参数:
            dim_in (int): 输入维度（通道数），即Transformer token的维度。
            patch_size (int, 可选): 分块尺寸。默认值为 14。
            output_dim (int, 可选): 输出通道数。例如，深度图为 1，带置信度则为 2，这里默认为 4，可能用于多任务或复杂表示。
            activation (str, 可选): 预测结果的激活函数类型。默认值为 "inv_log"（逆对数函数）。
            conf_activation (str, 可选): 置信度激活函数类型。默认值为 "expp1"（exp(x)+1 函数）。
            features (int, 可选): 中间特征表示的通道数（例如 RefineNet 的通道数）。默认值为 256。
            out_channels (List[int], 可选): 每个中间层（即用于融合的层）的输出通道数。
            intermediate_layer_idx (List[int], 可选): 用于DPT的、来自聚合令牌的层索引列表。
            pos_embed (bool, 可选): 是否使用位置嵌入（在将 tokens 转换为 feature map 后应用）。默认值为 True。
            feature_only (bool, 可选): 若设为True，仅返回融合后的特征，不包含最后几层网络和激活函数头。默认值为 False。
            down_ratio (int, 可选): 输出分辨率的下采样系数。默认值为 1（即输出分辨率与输入图像相同）。
        """

    def __init__(
            self,
            dim_in: int,
            patch_size: int = 14,
            output_dim: int = 4,
            activation: str = "inv_log",
            conf_activation: str = "expp1",
            features: int = 256,
            out_channels: List[int] = [256, 512, 1024, 1024],
            intermediate_layer_idx: List[int] = [1, 3, 5, 7],
            # intermediate_layer_idx: List[int] = [0, 1, 2, 3],
            pos_embed: bool = True,
            feature_only: bool = False,
            down_ratio: int = 1,
    ) -> None:
        super(EN_head, self).__init__()
        self.patch_size = patch_size
        self.activation = activation
        self.conf_activation = conf_activation
        self.pos_embed = pos_embed
        self.feature_only = feature_only
        self.down_ratio = down_ratio
        self.intermediate_layer_idx = intermediate_layer_idx

        # 用于规范化输入的 LayerNorm
        self.norm = nn.LayerNorm(dim_in)

        # Projection layers for each output channel from tokens.
        # 将 Transformer token 维度 (dim_in) 投影到 RefineNet 期望的通道数 (oc)
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.RCB = nn.ModuleList(
            [RCB(oc) for oc in out_channels]
        )

        # Resize layers for upsampling feature maps.
        # 用于将不同尺度的特征图上采样到统一分辨率，以便送入 RefineNet
        self.resize_layers = nn.ModuleList(
            [
                # 第一个特征 (L4): 尺寸较小，使用 4x 反卷积
                nn.ConvTranspose2d(
                    in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                # 第二个特征 (L3): 使用 2x 反卷积
                nn.ConvTranspose2d(
                    in_channels=out_channels[1], out_channels=out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                # 第三个特征 (L2): 保持原尺寸（Identity）
                nn.Identity(),
                # 第四个特征 (L1): 尺寸较大，使用 2x 卷积降采样
                nn.Conv2d(
                    in_channels=out_channels[3], out_channels=out_channels[3], kernel_size=3, stride=2, padding=1
                ),
            ]
        )

        # Scratch module groups the refinement network components (RefineNet)
        self.scratch = _make_scratch(out_channels, features, expand=False)

        # Attach additional modules to scratch. (RefineNet 结构)
        self.scratch.stem_transpose = None
        # RefineNet 融合模块 (FeatureFusionBlock)
        self.scratch.refinenet1 = _make_fusion_block(features)  # 用于融合 L1 和 L2 的输出
        self.scratch.refinenet2 = _make_fusion_block(features)  # 用于融合 L2 和 L3 的输出
        self.scratch.refinenet3 = _make_fusion_block(features)  # 用于融合 L3 和 L4 的输出
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)  # L4 的起始 RefineNet

        head_features_1 = features
        head_features_2 = 32

        # 最后的输出卷积层
        if feature_only:
            # 如果只输出特征，使用一个 Conv2D 保持通道数
            self.scratch.output_conv1 = nn.Conv2d(head_features_1, head_features_1, kernel_size=3, stride=1, padding=1)
        else:
            # 如果要输出预测结果和置信度
            # 这里改成输出到增强后的图像通道数 (output_dim)
            # scratch 暂时作为增强解码器
            self.scratch.output_conv1 = nn.Conv2d(
                head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
            )
            conv2_in_channels = head_features_1 // 2

            # 最终预测头：Conv2D -> ReLU -> Conv2D (输出 output_dim 个通道)
            self.scratch.output_conv2 = nn.Sequential(
                nn.Conv2d(conv2_in_channels, head_features_2, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0),
                # nn.Sigmoid(),
            )

    def forward(
            self,
            aggregated_tokens_list: List[torch.Tensor],
            images: torch.Tensor,
            patch_start_idx: int,
            frames_chunk_size: int = 8,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
                DPT头的前向传播过程，支持按帧分块（chunking frames）方式处理数据。

                参数:
                    aggregated_tokens_list (List[Tensor]): 来自Transformer不同层的令牌张量列表。
                        张量形状: [B, S, N_tokens, D]
                    images (Tensor): 输入图像，形状为 [B, S, 3, H, W]，取值范围为 [0, 1]。
                        B: 批次大小，S: 序列长度，3: RGB通道数，H: 高度，W: 宽度
                    patch_start_idx (int): 令牌序列中图像分块令牌（patch tokens）的起始索引。
                        用于区分图像分块令牌与其他类型令牌（如相机令牌、注册令牌）。
                    frames_chunk_size (int, 可选): 每个分块中处理的帧数。
                        若设为None或大于序列长度S，则一次性处理所有帧。默认值：8。

                返回:
                    Tensor 或 Tuple[Tensor, Tensor]:
                        - 若feature_only=True：特征图，形状为 [B, S, C, H_out, W_out]
                        - 其他情况：包含（预测结果, 置信度）的元组，两者形状均为 [B, S, 1, H_out, W_out]
                """
        B, S, _, H, W = images.shape

        # If frames_chunk_size is not specified or greater than S, process all frames at once
        if frames_chunk_size is None or frames_chunk_size >= S:
            # 直接调用核心实现函数处理整个序列
            return self._forward_impl(aggregated_tokens_list, images, patch_start_idx)

        # Otherwise, process frames in chunks to manage memory usage
        assert frames_chunk_size > 0

        # Process frames in batches
        all_preds = []
        all_conf = []

        # 遍历序列，按 frames_chunk_size 分块
        for frames_start_idx in range(0, S, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, S)

            # Process batch of frames
            if self.feature_only:
                chunk_output = self._forward_impl(
                    aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx
                )
                all_preds.append(chunk_output)
            else:
                chunk_preds, chunk_conf = self._forward_impl(
                    aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx
                )
                all_preds.append(chunk_preds)
                all_conf.append(chunk_conf)

        # Concatenate results along the sequence dimension
        if self.feature_only:
            return torch.cat(all_preds, dim=1)
        else:
            return torch.cat(all_preds, dim=1), torch.cat(all_conf, dim=1)

    def _forward_impl(
            self,
            aggregated_tokens_list: List[torch.Tensor],
            images: torch.Tensor,
            patch_start_idx: int,
            frames_start_idx: int = None,
            frames_end_idx: int = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        DPT 头前向传播的核心实现。

        本方法用于处理序列中的特定帧块（chunk）。

        参数:
            aggregated_tokens_list (List[Tensor]): 来自 Transformer 不同层的令牌张量列表。
            images (Tensor): 输入图像，形状为 [B, S_chunk, 3, H, W]（如果已切分）或 [B, S, 3, H, W]（如果未切分）。
            patch_start_idx (int): 图像分块令牌（patch tokens）的起始索引。
            frames_start_idx (int, optional): 待处理帧的起始索引（仅用于切分原始 aggregated_tokens_list）。
            frames_end_idx (int, optional): 待处理帧的结束索引（仅用于切分原始 aggregated_tokens_list）。

        返回:
            Tensor 或 Tuple[Tensor, Tensor]: 特征图，或 (预测结果, 置信度) 的元组。
        """
        # 如果是分块处理，先切分 images 张量
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape

        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = []
        dpt_idx = 0

        # 1. 处理来自 Transformer 的多层 tokens
        for layer_idx in self.intermediate_layer_idx:
            # 提取 patch tokens (跳过 cls token, reg token 等)
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            # Select frames if processing a chunk
            if frames_start_idx is not None and frames_end_idx is not None:
                # 只保留当前处理的帧块
                x = x[:, frames_start_idx:frames_end_idx]

            # 将 (B, S, N_patches, D) 压平成 (B*S, N_patches, D)
            x = x.reshape(B * S, -1, x.shape[-1])

            x = self.norm(x)

            # 将 (B*S, N_patches, D) 转置成 (B*S, D, N_patches)
            # 再 reshape 成 feature map: (B*S, D, patch_h, patch_w)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))

            # 投影到 RefineNet 期望的通道数
            x = self.projects[dpt_idx](x)
            # x = self.RCB[dpt_idx](x)

            # 应用位置嵌入
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)

            # 应用上采样/下采样层以匹配 RefineNet 的输入分辨率
            x = self.resize_layers[dpt_idx](x)

            out.append(x)
            dpt_idx += 1

        # 2. RefineNet 融合特征 融合得到B*S，C=feature，H * down_ratio，W * down_ratio
        out = self.scratch_forward(out)

        # 3. 上采样到目标输出分辨率
        # 目标分辨率: (H / down_ratio, W / down_ratio)
        out = custom_interpolate(
            out,
            (int(patch_h * self.patch_size / self.down_ratio), int(patch_w * self.patch_size / self.down_ratio)),
            mode="bilinear",
            align_corners=True,
        )

        # 4. 再次应用位置嵌入 (可选)
        # if self.pos_embed:
        #     out = self._apply_pos_embed(out, W, H)

        # 5. 输出结果
        if self.feature_only:
            # 只返回特征图，形状: (B, S, C, H_out, W_out)
            return out.view(B, S, *out.shape[1:])

        # 否则，经过最终的预测头
        out = self.scratch.output_conv2(out)
        return out.view(B, S, *out.shape[1:])  # , None
        # # 通过激活函数分离预测结果 (preds) 和置信度 (conf)
        # preds, conf = activate_head(out, activation=self.activation, conf_activation=self.conf_activation)
        #
        # # 恢复批次和序列维度 (B, S, C, H_out, W_out)
        # preds = preds.view(B, S, *preds.shape[1:])
        # conf = conf.view(B, S, *conf.shape[1:])
        # return preds, conf

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """
        为特征图添加位置嵌入，增强空间位置信息。
              参数:
            x: 输入特征图 [B, C, H', W']
            W/H: 原始图像的宽高
            ratio: 位置嵌入的缩放比例，控制嵌入强度
        """
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        # 创建一个 UV 坐标网格 (标准化的网格坐标)
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        # 将网格坐标转换为可学习的位置嵌入形式，通道数与 x 匹配 (x.shape[1])
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        # 缩放嵌入值
        pos_embed = pos_embed * ratio
        # 调整维度以进行广播加法: (1, C, H, W)
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        # 特征图加上位置嵌入
        return x + pos_embed

    def scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the fusion blocks (RefineNet).

        Args:
            features (List[Tensor]): List of feature maps from different layers (L4, L3, L2, L1).

        Returns:
            Tensor: Fused feature map.
        """
        # 解包特征 (假设顺序为 L4, L3, L2, L1, 即从低分辨率到高分辨率)
        layer_1, layer_2, layer_3, layer_4 = features

        # 对每个特征图应用一个 3x3 卷积 (来自 _make_scratch 中的 layerX_rn)
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        # 融合过程 (从 L4 开始，逐步融合到 L1)
        # L4 -> RefineNet4 (无残差连接)
        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        del layer_4_rn, layer_4

        # (Fused L4) + L3 -> RefineNet3
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        del layer_3_rn, layer_3

        # (Fused L4-L3) + L2 -> RefineNet2
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        del layer_2_rn, layer_2

        # (Fused L4-L2) + L1 -> RefineNet1 (上采样到最终特征分辨率)
        out = self.scratch.refinenet1(out, layer_1_rn)
        del layer_1_rn, layer_1

        # 经过第一个输出卷积 (output_conv1)
        out = self.scratch.output_conv1(out)
        return out


################################################################################
# Modules (辅助模块)
################################################################################


def _make_fusion_block(features: int, size: int = None, has_residual: bool = True, groups: int = 1) -> nn.Module:
    """创建 FeatureFusionBlock 实例 (RefineNet 的一个核心组件)"""
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=True),
        deconv=False,
        bn=False,
        expand=False,
        align_corners=True,
        size=size,
        has_residual=has_residual,
        groups=groups,
    )


def _make_scratch(in_shape: List[int], out_shape: int, groups: int = 1, expand: bool = False) -> nn.Module:
    """创建 scratch module，包含对输入特征进行通道数调整的 3x3 卷积层 (layerX_rn)"""
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    if len(in_shape) >= 4:
        out_shape4 = out_shape

    # 如果 expand 为 True，输出通道数会随层级增加 (例如 256, 512, 1024, ...)
    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        if len(in_shape) >= 4:
            out_shape4 = out_shape * 8

    # 3x3 卷积，用于将输入特征的通道数 (in_shape[i]) 调整到 RefineNet 期望的通道数 (out_shapeX)
    scratch.layer1_rn = nn.Conv2d(
        in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups
    )
    scratch.layer2_rn = nn.Conv2d(
        in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups
    )
    scratch.layer3_rn = nn.Conv2d(
        in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups
    )
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(
            in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups
        )
    return scratch


class ResidualConvUnit(nn.Module):
    """Residual convolution module (残差卷积单元)."""

    def __init__(self, features, activation, bn, groups=1):
        """Init.

        Args:
            features (int): number of features (通道数)
        """
        super().__init__()

        self.bn = bn
        self.groups = groups
        # 两个 3x3 卷积层
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)

        self.norm1 = None  # 批归一化 (BatchNorm) 或其他归一化层 (此处未使用)
        self.norm2 = None

        self.activation = activation  # 激活函数 (例如 ReLU)
        # 用于残差连接 (x + out) 的量化友好加法器
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x):
        """Forward pass.

        Args:
            x (tensor): input

        Returns:
            tensor: output
        """
        # 标准残差块结构: Activation -> Conv1 -> Norm1 -> Activation -> Conv2 -> Norm2 -> Add(x)
        out = self.activation(x)
        out = self.conv1(out)
        if self.norm1 is not None:
            out = self.norm1(out)

        out = self.activation(out)
        out = self.conv2(out)
        if self.norm2 is not None:
            out = self.norm2(out)

        # 残差连接: out = out + x
        return self.skip_add.add(out, x)


class FeatureFusionBlock(nn.Module):
    """Feature fusion block (特征融合块), RefineNet 的核心组件."""

    def __init__(
            self,
            features,
            activation,
            deconv=False,
            bn=False,
            expand=False,
            align_corners=True,
            size=None,
            has_residual=True,
            groups=1,
    ):
        """Init.

        Args:
            features (int): number of features (输入通道数)
        """
        super(FeatureFusionBlock, self).__init__()

        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = groups
        self.expand = expand
        out_features = features

        # 如果 expand 为 True，则输出通道数减半
        if self.expand == True:
            out_features = features // 2

        # 1x1 卷积，用于调整最终输出的通道数
        self.out_conv = nn.Conv2d(
            features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=self.groups
        )

        # 第一个 RCU (用于处理跳跃连接 xs[1] 的残差分支)
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation, bn, groups=self.groups)

        self.has_residual = has_residual
        # 第二个 RCU (用于处理融合后的特征)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn, groups=self.groups)

        self.skip_add = nn.quantized.FloatFunctional()
        self.size = size  # 预设的上采样目标尺寸

    def forward(self, *xs, size=None):
        """Forward pass.
           Args:
               xs (Tuple[Tensor, Tensor]): 两个输入特征图，xs[0] 是上一个 RefineNet 的输出，xs[1] 是当前层级的跳跃连接。
               size (Tuple[int, int], optional): 运行时指定上采样目标尺寸。

        Returns:
            tensor: output
        """
        output = xs[0]  # 上一层 RefineNet 的输出

        if self.has_residual:
            # 对跳跃连接 (xs[1]) 应用 RCU1
            res = self.resConfUnit1(xs[1])
            # 将上一个 RefineNet 输出和处理过的跳跃连接相加 (特征融合)
            output = self.skip_add.add(output, res)

        # 对融合后的特征应用 RCU2
        output = self.resConfUnit2(output)

        # 确定上采样尺寸 (size 优先级最高，其次是 self.size, 最后默认 2x)
        if (size is None) and (self.size is None):
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": self.size}
        else:
            modifier = {"size": size}

        # 上采样
        output = custom_interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)

        # 1x1 卷积调整通道数
        output = self.out_conv(output)

        return output


def custom_interpolate(
        x: torch.Tensor,
        size: Tuple[int, int] = None,
        scale_factor: float = None,
        mode: str = "bilinear",
        align_corners: bool = True,
) -> torch.Tensor:
    """
    Custom interpolate to avoid INT_MAX issues in nn.functional.interpolate (自定义插值函数，避免内存溢出问题).

    当输出张量的元素总数大于某个阈值 (INT_MAX) 时，分批 (chunk) 处理以节省内存。
    """
    if size is None:
        # 如果未指定 size，根据 scale_factor 计算目标尺寸
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))

    # 预设的元素数量最大值 (1.6 Billion)
    INT_MAX = 1610612736

    # 计算输出张量的总元素数量
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]

    if input_elements > INT_MAX:
        # 如果超出限制，进行分块
        chunks = torch.chunk(x, chunks=(input_elements // INT_MAX) + 1, dim=0)
        # 对每个分块进行插值
        interpolated_chunks = [
            nn.functional.interpolate(chunk, size=size, mode=mode, align_corners=align_corners) for chunk in chunks
        ]
        # 重新拼接
        x = torch.cat(interpolated_chunks, dim=0)
        return x.contiguous()
    else:
        # 否则，直接进行插值
        return nn.functional.interpolate(x, size=size, mode=mode, align_corners=align_corners)