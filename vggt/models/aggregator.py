# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint #PyTorch 提供的显存优化工具 **，核心是 “用计算换内存” 的梯度检查点技术 **，专门解决大模型 / 长序列训练时的显存不足问题。
from typing import Optional, Tuple, Union, List, Dict, Any

from winerror import NOERROR

from vggt.layers import PatchEmbed
from vggt.layers.block import Block
from vggt.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from vggt.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Aggregator(nn.Module):
    """
    聚合器（Aggregator）对输入帧执行交替注意力（alternating-attention）操作，
    该机制在 VGGT（视觉几何锚定Transformer，Visual Geometry Grounded Transformer）中有详细描述。

    注意：需设置 model.train() 以启用梯度检查点（gradient checkpointing）功能，从而降低显存占用。

    参数:
        img_size (int): 图像尺寸（单位：像素）。
        patch_size (int): 图像分块嵌入（PatchEmbed）中每个分块的尺寸。
        embed_dim (int): 令牌嵌入（token embeddings）的维度。
        depth (int): 块（blocks）的数量。
        num_heads (int): 注意力头（attention heads）的数量。
        mlp_ratio (float): 多层感知器（MLP）隐藏层维度与嵌入维度的比值。
        num_register_tokens (int): 注册令牌（register tokens）的数量。
        block_fn (nn.Module): 注意力机制使用的块类型（默认使用 Block）。
        qkv_bias (bool): 是否在 QKV 投影中包含偏置项。
        proj_bias (bool): 是否在输出投影中包含偏置项。
        ffn_bias (bool): 是否在 MLP 层中包含偏置项。
        patch_embed (str): 图像分块嵌入的类型，例如 "conv" 或 "dinov2_vitl14_reg"。
        aa_order (list[str]): 交替注意力的执行顺序，例如 ["frame", "global"]。
        aa_block_size (int): 切换注意力类型前，每种注意力类型下分组的块数量。
                             若无特殊需求，设置为 1 即可。
        qk_norm (bool): 是否对 QK 进行归一化。
        rope_freq (int): 旋转位置嵌入（rotary embedding）的基准频率。设置为 -1 则禁用该功能。
        init_values (float): 层缩放（layer scale）的初始化缩放系数。
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=768,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="conv",#dinov2_vitb14_reg
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
    ):
        super().__init__()

        self.__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim)

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        # 帧交叉注意力块
        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        # 全局交叉注意力块
        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        # 特殊token的初始化
        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        # self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        # self.patch_start_idx = 1 + num_register_tokens
        self.patch_start_idx = num_register_tokens

        # Initialize parameters with small values
        # nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        self.use_reentrant = False # hardcoded to False

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=768,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """

        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], int]:
        """
                参数:
                    images (torch.Tensor): 输入图像，形状为 [B, S, 3, H, W]，取值范围为 [0, 1]。
                        B: 批次大小，S: 序列长度，3: RGB 通道数，H: 高度，W: 宽度

                返回:
                    (list[torch.Tensor], int):
                        注意力块的输出列表，
                        以及表示图像分块令牌（patch tokens）起始位置的 patch_start_idx（分块起始索引）。
                """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        images = ((images - self._resnet_mean) / self._resnet_std).to('cuda')

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        _, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        # camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)

        # Concatenate special tokens with patch tokens
        # tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        tokens = torch.cat([register_token, patch_tokens], dim=1)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
            # (B*S, P, 2)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = self._process_global_attention(
                        tokens, B, S, P, C, global_idx, pos=pos
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates
        return output_list, self.patch_start_idx

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.frame_blocks[frame_idx], tokens, pos, use_reentrant=self.use_reentrant)
                #tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            else:
                tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.global_blocks[global_idx], tokens, pos, use_reentrant=self.use_reentrant)
                #tokens = self.global_blocks[global_idx](tokens, pos=pos)
            else:
                tokens = self.global_blocks[global_idx](tokens, pos=pos)
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates

class Aggregator_v2(nn.Module):
    """
    # v2 版本：
    # 1.通过光照估计模块进行输入的分解
    """
    """
    聚合器（Aggregator）对输入帧执行交替注意力（alternating-attention）操作，
    该机制在 VGGT（视觉几何锚定Transformer，Visual Geometry Grounded Transformer）中有详细描述。

    注意：需设置 model.train() 以启用梯度检查点（gradient checkpointing）功能，从而降低显存占用。

    参数:
        img_size (int): 图像尺寸（单位：像素）。
        patch_size (int): 图像分块嵌入（PatchEmbed）中每个分块的尺寸。
        embed_dim (int): 令牌嵌入（token embeddings）的维度。
        depth (int): 块（blocks）的数量。
        num_heads (int): 注意力头（attention heads）的数量。
        mlp_ratio (float): 多层感知器（MLP）隐藏层维度与嵌入维度的比值。
        num_register_tokens (int): 注册令牌（register tokens）的数量。
        block_fn (nn.Module): 注意力机制使用的块类型（默认使用 Block）。
        qkv_bias (bool): 是否在 QKV 投影中包含偏置项。
        proj_bias (bool): 是否在输出投影中包含偏置项。
        ffn_bias (bool): 是否在 MLP 层中包含偏置项。
        patch_embed (str): 图像分块嵌入的类型，例如 "conv" 或 "dinov2_vitl14_reg"。
        aa_order (list[str]): 交替注意力的执行顺序，例如 ["frame", "global"]。
        aa_block_size (int): 切换注意力类型前，每种注意力类型下分组的块数量。
                             若无特殊需求，设置为 1 即可。
        qk_norm (bool): 是否对 QK 进行归一化。
        rope_freq (int): 旋转位置嵌入（rotary embedding）的基准频率。设置为 -1 则禁用该功能。
        init_values (float): 层缩放（layer scale）的初始化缩放系数。
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=768,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="conv",#dinov2_vitb14_reg conv
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
    ):
        super().__init__()

        self.__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim)

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        # 帧交叉注意力块
        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        # 全局交叉注意力块
        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        # 特殊token的初始化
        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        # self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        # self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        # self.patch_start_idx = 1 + num_register_tokens
        # self.patch_start_idx = num_register_tokens
        self.patch_start_idx = 0

        # Initialize parameters with small values
        # nn.init.normal_(self.camera_token, std=1e-6)
        # nn.init.normal_(self.register_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        self.use_reentrant = False # hardcoded to False

        # v2新增：光照估计模块
        self.IE = Illumination_Estimator(32)

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=768,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """
        self.illu_fea_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=32, embed_dim=embed_dim)
        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], int, torch.Tensor]:
        """
                参数:
                    images (torch.Tensor): 输入图像，形状为 [B, S, 3, H, W]，取值范围为 [0, 1]。
                        B: 批次大小，S: 序列长度，3: RGB 通道数，H: 高度，W: 宽度

                返回:
                    (list[torch.Tensor], int):
                        注意力块的输出列表，
                        以及表示图像分块令牌（patch tokens）起始位置的 patch_start_idx（分块起始索引）。
                """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        ##############################################
        ##############################################
        # v2新增：光照估计模块处理
        images=images.to('cuda')
        illu_fea=[]
        illu_map=[]
        for i in range(S):
            illu_fea_, illu_map_ = self.IE(images[:,i,:,:,:])
            illu_fea.append(illu_fea_)
            illu_map.append(illu_map_)
        illu_fea = torch.stack(illu_fea, dim=1)
        illu_map = torch.stack(illu_map, dim=1)
        images_ = images * illu_map + images
        # print(images_.min(), images_.max())
        ##############################################
        ##############################################

        # Normalize images and reshape for patch embed
        images = ((images_ - self._resnet_mean) / self._resnet_std).to('cuda')

        # Reshape to [B*S, C, H, W] for patch embedding
        patch_tokens = self.patch_embed(images.view(B * S, C_in, H, W))
        illu_fea_tokens = self.illu_fea_embed(illu_fea.view(B * S, 32, H, W))

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        _, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        # camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        # register_token = slice_expand_and_flatten(self.register_token, B, S)

        # Concatenate special tokens with patch tokens
        # tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        # tokens = torch.cat([register_token, patch_tokens], dim=1)
        tokens = patch_tokens

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
            # (B*S, P, 2)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos, illu_fea_tokens=illu_fea_tokens
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = self._process_global_attention(
                        tokens, B, S, P, C, global_idx, pos=pos, illu_fea_tokens=illu_fea_tokens
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates
        return output_list, self.patch_start_idx, images_

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None, illu_fea_tokens=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        ##############################################
        ##############################################
        # v2新增：帧注意力引入光照特征引导
        # illu_fea_tokens: (B*S, P, C)
        if illu_fea_tokens is not None:
            frame_illu_fea = illu_fea_tokens.view(B, S, P, C).view(B * S, P, C)
        else:
            frame_illu_fea = None
        ##############################################
        ##############################################

        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.frame_blocks[frame_idx], tokens, pos, frame_illu_fea, use_reentrant=self.use_reentrant)
                #tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            else:
                tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None, illu_fea_tokens=None):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """

        ##############################################
        ##############################################
        # v2新增：全局注意力引入光照特征引导
        # illu_fea_tokens: (B*S, P, C)
        if illu_fea_tokens is not None:
            global_illu_fea = illu_fea_tokens.reshape(B, S, P, C).reshape(B, S * P, C)
        else:
            global_illu_fea = None
        ##############################################
        ##############################################

        if tokens.shape != (B, S * P, C):
            tokens = tokens.reshape(B, S, P, C).reshape(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.reshape(B, S, P, 2).reshape(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.global_blocks[global_idx], tokens, pos, global_illu_fea, use_reentrant=self.use_reentrant)
                #tokens = self.global_blocks[global_idx](tokens, pos=pos)
            else:
                tokens = self.global_blocks[global_idx](tokens, pos=pos)
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates

class Aggregator_v3(nn.Module):
    """
    # v3 版本：
    # 1.在v2基础上（通过光照估计模块进行输入的分解）
    # 2.v3在每一个注意力块后引入卷积模块进行特征整合和残差连接——增强去噪能力
    """

    """
    聚合器（Aggregator）对输入帧执行交替注意力（alternating-attention）操作，
    该机制在 VGGT（视觉几何锚定Transformer，Visual Geometry Grounded Transformer）中有详细描述。

    注意：需设置 model.train() 以启用梯度检查点（gradient checkpointing）功能，从而降低显存占用。

    参数:
        img_size (int): 图像尺寸（单位：像素）。
        patch_size (int): 图像分块嵌入（PatchEmbed）中每个分块的尺寸。
        embed_dim (int): 令牌嵌入（token embeddings）的维度。
        depth (int): 块（blocks）的数量。
        num_heads (int): 注意力头（attention heads）的数量。
        mlp_ratio (float): 多层感知器（MLP）隐藏层维度与嵌入维度的比值。
        num_register_tokens (int): 注册令牌（register tokens）的数量。
        block_fn (nn.Module): 注意力机制使用的块类型（默认使用 Block）。
        qkv_bias (bool): 是否在 QKV 投影中包含偏置项。
        proj_bias (bool): 是否在输出投影中包含偏置项。
        ffn_bias (bool): 是否在 MLP 层中包含偏置项。
        patch_embed (str): 图像分块嵌入的类型，例如 "conv" 或 "dinov2_vitl14_reg"。
        aa_order (list[str]): 交替注意力的执行顺序，例如 ["frame", "global"]。
        aa_block_size (int): 切换注意力类型前，每种注意力类型下分组的块数量。
                             若无特殊需求，设置为 1 即可。
        qk_norm (bool): 是否对 QK 进行归一化。
        rope_freq (int): 旋转位置嵌入（rotary embedding）的基准频率。设置为 -1 则禁用该功能。
        init_values (float): 层缩放（layer scale）的初始化缩放系数。
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=768,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="conv",#dinov2_vitb14_reg conv
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
    ):
        super().__init__()

        self.__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim)

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        # 帧交叉注意力块
        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        # 全局交叉注意力块
        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        # 特殊token的初始化
        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        # self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        # self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        # self.patch_start_idx = 1 + num_register_tokens
        # self.patch_start_idx = num_register_tokens
        self.patch_start_idx = 0

        # Initialize parameters with small values
        # nn.init.normal_(self.camera_token, std=1e-6)
        # nn.init.normal_(self.register_token, std=1e-6)

        # # Register normalization constants as buffers
        # for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
        #     self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        self.use_reentrant = False # hardcoded to False

        # v2新增：光照估计模块
        self.IE = Illumination_Estimator(32)

        # v3新增：卷积整合模块
        self.conv_aa_block = nn.ModuleList(
            [
                nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, bias=False)
                for _ in range(depth)
            ])
        # self.conv_aa_block = nn.ModuleList(
        #     [
        #         nn.Sequential(
        #             nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, bias=False),
        #             LSDB(embed_dim, embed_dim)
        #         )
        #         for _ in range(depth)
        #     ]
        # )
        self.conv_after_aa_blocks = nn.ConvTranspose2d( embed_dim, 3, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=768,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """
        self.illu_fea_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=32, embed_dim=embed_dim)
        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], int, torch.Tensor]:
        """
                参数:
                    images (torch.Tensor): 输入图像，形状为 [B, S, 3, H, W]，取值范围为 [0, 1]。
                        B: 批次大小，S: 序列长度，3: RGB 通道数，H: 高度，W: 宽度

                返回:
                    (list[torch.Tensor], int):
                        注意力块的输出列表，
                        以及表示图像分块令牌（patch tokens）起始位置的 patch_start_idx（分块起始索引）。
                """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        # images = ((images - self._resnet_mean) / self._resnet_std).to('cuda')

        ##############################################
        ##############################################
        # v2新增：光照估计模块处理
        images=images.to('cuda')
        illu_fea=[]
        illu_map=[]
        for i in range(S):
            illu_fea_, illu_map_ = self.IE(images[:,i,:,:,:])
            illu_fea.append(illu_fea_)
            illu_map.append(illu_map_)
        illu_fea = torch.stack(illu_fea, dim=1)
        illu_map = torch.stack(illu_map, dim=1)
        images = images * illu_map + images
        # print(images_.min(), images_.max())
        ##############################################
        ##############################################

        # Reshape to [B*S, C, H, W] for patch embedding
        patch_tokens = self.patch_embed(images.view(B * S, C_in, H, W))
        # illu_fea_tokens = self.illu_fea_embed(illu_fea.view(B * S, 32, H, W))
        illu_fea_tokens = None

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]
        tokens = patch_tokens
        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
            # (B*S, P, 2)
        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for n in range(self.aa_block_num):

            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos, illu_fea_tokens=illu_fea_tokens
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = self._process_global_attention(
                        tokens, B, S, P, C, global_idx, pos=pos, illu_fea_tokens=illu_fea_tokens
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")
            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

            ##############################################
            # v3新增：在每一个注意力块后引入卷积模块进行特征整合和残差连接——增强去噪能力
            if tokens.shape != (B * S, P, C):
                tokens = tokens.view(B, S, P, C).view(B * S, P, C)
            token_unembed = tokens.transpose(1, 2).reshape(B * S, C, H // self.patch_size, W // self.patch_size)
            tokens = tokens + self.conv_aa_block[n](token_unembed).transpose(1, 2).reshape(B * S, P, C)
            ##############################################


        ##############################################
        # v3新增：在所有的注意力块结束后引入卷积模块进行特征整合和残差连接——增强去噪能力
        # if tokens.shape != (B * S, P, C):
        #     tokens = tokens.view(B, S, P, C).view(B * S, P, C)
        # tokens = self.norm(tokens)
        # token_unembed = tokens.transpose(1, 2).reshape(B * S, C, H // self.patch_size, W // self.patch_size)
        # images_en = images + self.conv_after_aa_blocks(token_unembed).reshape(B, S, 3, H, W)
        # images_en = images_en * self._resnet_std + self._resnet_mean
        ##############################################

        del concat_inter
        del frame_intermediates
        del global_intermediates
        return output_list, self.patch_start_idx, images

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None, illu_fea_tokens=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        ##############################################
        ##############################################
        # v2新增：帧注意力引入光照特征引导
        # illu_fea_tokens: (B*S, P, C)
        if illu_fea_tokens is not None:
            frame_illu_fea = illu_fea_tokens.view(B, S, P, C).view(B * S, P, C)
        else:
            frame_illu_fea = None
        ##############################################
        ##############################################

        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.frame_blocks[frame_idx], tokens, pos, frame_illu_fea, use_reentrant=self.use_reentrant)
                #tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            else:
                tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None, illu_fea_tokens=None):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """

        ##############################################
        ##############################################
        # v2新增：全局注意力引入光照特征引导
        # illu_fea_tokens: (B*S, P, C)
        if illu_fea_tokens is not None:
            global_illu_fea = illu_fea_tokens.reshape(B, S, P, C).reshape(B, S * P, C)
        else:
            global_illu_fea = None
        ##############################################
        ##############################################

        if tokens.shape != (B, S * P, C):
            tokens = tokens.reshape(B, S, P, C).reshape(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.reshape(B, S, P, 2).reshape(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.global_blocks[global_idx], tokens, pos, global_illu_fea, use_reentrant=self.use_reentrant)
                #tokens = self.global_blocks[global_idx](tokens, pos=pos)
            else:
                tokens = self.global_blocks[global_idx](tokens, pos=pos)
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates
def slice_expand_and_flatten(token_tensor, B, S):
    """
    针对多帧处理场景，处理形状为 (1, 2, X, C) 的专用令牌（specialized tokens）：
    1) 第一个位置（索引=0）仅用于第一帧
    2) 第二个位置（索引=1）用于剩余所有帧（共 S-1 帧）
    3) 将两者扩展至匹配批次大小 B
    4) 拼接形成形状为 (B, S, X, C) 的张量，其中每个序列包含 1 个第一位置令牌，
       后跟 (S-1) 个第二位置令牌
    5) 展平为形状 (B*S, X, C) 以进行后续处理

    返回:
        torch.Tensor: 处理后的令牌，形状为 (B*S, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    """
        注意这里没有 .clone() 或 .repeat()，意味着
        在计算图上，所有 batch 实际上都共享同一个token
        参数的 memory 引用，只是逻辑上“看起来”每个batch
        有独立的token。
    """
    # Concatenate => shape (B, S, ...)
    combined = torch.cat([query, others], dim=1)

    # Finally flatten => shape (B*S, ...)
    combined = combined.view(B * S, *combined.shape[2:])
    return combined

class Illumination_Estimator(nn.Module):
    def __init__(
            self, n_fea_middle, n_fea_in=4, n_fea_out=3):  # __init__部分是内部属性，而forward的输入才是外部输入
        super(Illumination_Estimator, self).__init__()

        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)

        self.depth_conv = nn.Conv2d(
            n_fea_middle, n_fea_middle, kernel_size=5, padding=2, bias=True, groups=n_fea_in)

        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img):
        # img:        b,c=3,h,w
        # mean_c:     b,c=1,h,w

        # illu_fea:   b,c,h,w
        # illu_map:   b,c=3,h,w

        mean_c = img.mean(dim=1).unsqueeze(1)
        # stx()
        input = torch.cat([img, mean_c], dim=1)

        x_1 = self.conv1(input)
        illu_fea = self.depth_conv(x_1)
        illu_map = self.conv2(illu_fea)
        return illu_fea, illu_map

class LSDB(nn.Module):
    def __init__(self, in_nc, out_nc):
        super(LSDB, self).__init__()
        self.shallow = nn.Conv2d(in_nc, out_nc, 3, 1, 1)
        self.fu = nn.Sequential(
            nn.Conv2d(out_nc, out_nc*2, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(out_nc*2, out_nc*2, 1, 1, 0),
            nn.GELU())
        self.fv = nn.Sequential(
            nn.Conv2d(out_nc, out_nc, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(out_nc, out_nc, 1, 1, 0),
            nn.GELU())

    def forward(self, x):
        x = self.shallow(x)
        fu = self.fu(x)
        u = fu.view(fu.shape[0], fu.shape[1], -1)
        uT = u.permute(0, 2, 1)
        fv = self.fv(x)
        f = fv.view(fv.shape[0], fv.shape[1], -1)
        f = f.permute(0, 2, 1)
        v = torch.matmul(u, f)
        F = torch.matmul(uT, v)
        F = F.view(F.shape[0], x.shape[2], x.shape[3], x.shape[1])
        F = F.permute(0, 3, 1, 2)

        F = x + F
        return F