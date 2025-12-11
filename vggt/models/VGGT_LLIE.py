# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from vggt.models.aggregator import Aggregator_v3 as Aggregator
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.heads.track_head import TrackHead
from vggt.heads.enhance_head import EN_head
_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

class VGGT_LLIE(nn.Module, PyTorchModelHubMixin):
    def __init__(self, img_size=518, patch_size=14, embed_dim=768,
                 enable_camera=True, enable_point=True, enable_depth=True, enable_track=True):
        super().__init__()

        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)

        # self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        # self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if enable_point else None
        # self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1",feature_only=False) if enable_depth else None
        # self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_track else None
        self.enhance_head = EN_head(dim_in=2 * embed_dim, output_dim=3, activation="linear", conf_activation="expp1") if enable_depth else None

    def forward(self, images: torch.Tensor, query_points: torch.Tensor = None):
        """
        VGGT 模型的前向传播过程。

        参数:
            images (torch.Tensor): 输入图像，形状为 [S, 3, H, W] 或 [B, S, 3, H, W]，取值范围为 [0, 1]。
                B: 批次大小，S: 序列长度，3: RGB 通道数，H: 高度，W: 宽度
            query_points (torch.Tensor, 可选): 用于跟踪的查询点，以像素坐标表示。
                形状: [N, 2] 或 [B, N, 2]，其中 N 为查询点的数量。
                默认值: None

        返回:
            dict: 包含以下预测结果的字典：
                - pose_enc (torch.Tensor): 相机位姿编码，形状为 [B, S, 9]（来自最后一次迭代）
                - depth (torch.Tensor): 预测的深度图，形状为 [B, S, H, W, 1]
                - depth_conf (torch.Tensor): 深度预测的置信度分数，形状为 [B, S, H, W]
                - world_points (torch.Tensor): 每个像素的 3D 世界坐标，形状为 [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): 世界坐标点的置信度分数，形状为 [B, S, H, W]
                - images (torch.Tensor): 原始输入图像，保留用于可视化

                如果提供了 query_points，还会包含：
                - track (torch.Tensor): 点跟踪结果，形状为 [B, S, N, 2]（来自最后一次迭代），以像素坐标表示
                - vis (torch.Tensor): 跟踪点的可见性分数，形状为 [B, S, N]
                - conf (torch.Tensor): 跟踪点的置信度分数，形状为 [B, S, N]
        """
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
            
        # if query_points is not None and len(query_points.shape) == 2:
        #     query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        predictions = {}

        if self.enhance_head is not None:
            enhance_images = self.enhance_head(
                aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
            )
            enhance_images = images + enhance_images
            predictions["enhance_images"] = enhance_images
        # with torch.cuda.amp.autocast(enabled=False):
        #     if self.enhance_head is not None:
        #         enhance_images = self.enhance_head(
        #             aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
        #         )
        #         predictions["enhance_images"] = enhance_images
            # if self.camera_head is not None:
            #     pose_enc_list = self.camera_head(aggregated_tokens_list)
            #     predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
            #     predictions["pose_enc_list"] = pose_enc_list
                
            # if self.depth_head is not None:
            #     depth, depth_conf = self.depth_head(
            #         aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
            #     )
            #     predictions["depth"] = depth
            #     predictions["depth_conf"] = depth_conf

            # if self.point_head is not None:
            #     pts3d, pts3d_conf = self.point_head(
            #         aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
            #     )
            #     predictions["world_points"] = pts3d
            #     predictions["world_points_conf"] = pts3d_conf

        # if self.track_head is not None and query_points is not None:
        #     track_list, vis, conf = self.track_head(
        #         aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
        #     )
        #     predictions["track"] = track_list[-1]  # track of the last iteration
        #     predictions["vis"] = vis
        #     predictions["conf"] = conf

        if not self.training:
            predictions["images"] = images  # store the images for visualization during inference

        return predictions


class VGGT_LLIE_v2(nn.Module, PyTorchModelHubMixin):
    """
    # 引入Retinexformer思想的VGGT模型改进版本，用于低光图像增强任务。
    # 主要改进点包括：
    # 1. 引入Retienx理论对输入进行分解，并引入光照先验
    # 2. 在原有AA注意力机制模块基础上，引入光照特征进行注意力引导
    # 3. 暂时性保留DPT模块用于特征解码
    """
    def __init__(self, img_size=518, patch_size=14, embed_dim=768,
                 enable_camera=True, enable_point=True, enable_depth=True, enable_track=True):
        super().__init__()

        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)

        # self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        # self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if enable_point else None
        # self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1",feature_only=False) if enable_depth else None
        # self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_track else None
        self.enhance_head = EN_head(dim_in=2 * embed_dim, output_dim=3, activation="linear", conf_activation="expp1") if enable_depth else None

        # Register normalization constants as buffers
        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor, query_points: torch.Tensor = None):
        """
        VGGT 模型的前向传播过程。

        参数:
            images (torch.Tensor): 输入图像，形状为 [S, 3, H, W] 或 [B, S, 3, H, W]，取值范围为 [0, 1]。
                B: 批次大小，S: 序列长度，3: RGB 通道数，H: 高度，W: 宽度
            query_points (torch.Tensor, 可选): 用于跟踪的查询点，以像素坐标表示。
                形状: [N, 2] 或 [B, N, 2]，其中 N 为查询点的数量。
                默认值: None

        返回:
            dict: 包含以下预测结果的字典：
                - pose_enc (torch.Tensor): 相机位姿编码，形状为 [B, S, 9]（来自最后一次迭代）
                - depth (torch.Tensor): 预测的深度图，形状为 [B, S, H, W, 1]
                - depth_conf (torch.Tensor): 深度预测的置信度分数，形状为 [B, S, H, W]
                - world_points (torch.Tensor): 每个像素的 3D 世界坐标，形状为 [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): 世界坐标点的置信度分数，形状为 [B, S, H, W]
                - images (torch.Tensor): 原始输入图像，保留用于可视化

                如果提供了 query_points，还会包含：
                - track (torch.Tensor): 点跟踪结果，形状为 [B, S, N, 2]（来自最后一次迭代），以像素坐标表示
                - vis (torch.Tensor): 跟踪点的可见性分数，形状为 [B, S, N]
                - conf (torch.Tensor): 跟踪点的置信度分数，形状为 [B, S, N]
        """
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        # Normalize images and reshape for patch embed
        images = ((images - self._resnet_mean) / self._resnet_std).to('cuda')

        # if query_points is not None and len(query_points.shape) == 2:
        #     query_points = query_points.unsqueeze(0)
        predictions = {}

        aggregated_tokens_list, patch_start_idx, images_ = self.aggregator(images)
        predictions["images_"] = images_
        # predictions["enhance_images"] = images_en

        if self.enhance_head is not None:
            enhance_images = self.enhance_head(
                aggregated_tokens_list, images=images_, patch_start_idx=patch_start_idx
            )
            enhance_images = images_ + enhance_images
            enhance_images = (enhance_images * self._resnet_std) + self._resnet_mean
            predictions["enhance_images"] = enhance_images

        if not self.training:
            predictions["images"] = images  # store the images for visualization during inference

        return predictions