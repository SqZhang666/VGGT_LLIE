# Copyright (c) Meta Platforms, Inc.
# All rights reserved.
#
# 相机位姿预测模块 CameraHead 的源码
# 该模块从 transformer 生成的 token 表示中预测相机参数（旋转、平移、FOV 等）
# 使用“迭代精修”策略（iterative refinement），每次迭代预测姿态增量并累积

import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggt.layers import Mlp
from vggt.layers.block import Block
from vggt.heads.head_act import activate_pose


class CameraHead(nn.Module):
    """
    CameraHead 用于根据 token 表示预测相机参数。
    输入为 transformer 产生的 token（一般包含图像特征与相机 token），
    输出为相机姿态编码，包含平移 + 四元数旋转 + FOV。
    """

    def __init__(
        self,
        dim_in: int = 2048,                # token embedding 维度
        trunk_depth: int = 4,              # transformer 迭代 trunk 的层数
        pose_encoding_type: str = "absT_quaR_FoV",  # 位姿编码格式：绝对平移 + 四元数旋转 + 视场角
        num_heads: int = 16,
        mlp_ratio: int = 4,
        init_values: float = 0.01,
        trans_act: str = "linear",         # 平移的激活函数类型
        quat_act: str = "linear",          # 四元数旋转的激活函数
        fl_act: str = "relu",              # FOV 激活函数（relu 确保 FOV 大于 0）
    ):
        super().__init__()

        # pose 目标维度 = 3 (T) + 4 (R quaternion) + 2 (FOV) = 9
        if pose_encoding_type == "absT_quaR_FoV":
            self.target_dim = 9
        else:
            raise ValueError(f"Unsupported camera encoding type: {pose_encoding_type}")

        self.trans_act = trans_act
        self.quat_act = quat_act
        self.fl_act = fl_act
        self.trunk_depth = trunk_depth

        # trunk = 一系列 transformer block，用于精修 pose token
        self.trunk = nn.Sequential(
            *[
                Block(dim=dim_in, num_heads=num_heads, mlp_ratio=mlp_ratio, init_values=init_values)
                for _ in range(trunk_depth)
            ]
        )

        # token norm
        self.token_norm = nn.LayerNorm(dim_in)
        self.trunk_norm = nn.LayerNorm(dim_in)

        # 可学习 pose 起始 token (初始迭代输入)
        self.empty_pose_tokens = nn.Parameter(torch.zeros(1, 1, self.target_dim))
        self.embed_pose = nn.Linear(self.target_dim, dim_in)  # 映射到 token 空间

        # modulation 网络 — 生成 shift、scale、gate 参数以调制 LN
        self.poseLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim_in, 3 * dim_in, bias=True))

        # 不带仿射参数的 LN，后续会由 modulation 注入
        self.adaln_norm = nn.LayerNorm(dim_in, elementwise_affine=False, eps=1e-6)

        # 最后把 trunk 输出映射到相机编码向量（Δpose）
        self.pose_branch = Mlp(in_features=dim_in, hidden_features=dim_in // 2,
                               out_features=self.target_dim, drop=0)

    def forward(self, aggregated_tokens_list: list, num_iterations: int = 4) -> list:
        """
        前向传播入口：从 token 中提取相机 token 并执行迭代预测。

        aggregated_tokens_list: 多阶段 transformer 输出的 token 列表
                                取最后一层用于姿态预测
        num_iterations: 迭代精修次数（默认 4 次）

        返回: 每次迭代后的相机编码（已激活，即可直接使用）。
        """
        # 取最终 transformer 的 tokens (B, Seq, C)
        tokens = aggregated_tokens_list[-1]

        # pose token 为 tokens 的第 0 通道
        pose_tokens = tokens[:, :, 0]
        pose_tokens = self.token_norm(pose_tokens)  # LN

        pred_pose_enc_list = self.trunk_fn(pose_tokens, num_iterations)
        return pred_pose_enc_list

    def trunk_fn(self, pose_tokens: torch.Tensor, num_iterations: int) -> list:
        """
        主精修循环（iterative refinement）。
        每一次迭代都预测 Δpose 并累计。
        """
        B, S, C = pose_tokens.shape
        pred_pose_enc = None
        pred_pose_enc_list = []

        for _ in range(num_iterations):
            # 第一次迭代使用可学习的 empty pose 作为输入
            if pred_pose_enc is None:
                module_input = self.embed_pose(self.empty_pose_tokens.expand(B, S, -1))
            else:
                # detach 禁止反复反向传播（避免梯度膨胀）
                pred_pose_enc = pred_pose_enc.detach()
                module_input = self.embed_pose(pred_pose_enc)

            # modulation 生成 shift / scale / gate
            shift_msa, scale_msa, gate_msa = self.poseLN_modulation(module_input).chunk(3, dim=-1)

            # 自适应 LN（调制输入 token）
            pose_tokens_modulated = gate_msa * modulate(self.adaln_norm(pose_tokens), shift_msa, scale_msa)
            pose_tokens_modulated = pose_tokens_modulated + pose_tokens  # 残差

            # transformer trunk 精修 pose token
            pose_tokens_modulated = self.trunk(pose_tokens_modulated)

            # 预测 Δpose 编码
            pred_pose_enc_delta = self.pose_branch(self.trunk_norm(pose_tokens_modulated))

            # 累计预测：pose_{t+1} = pose_t + Δpose
            if pred_pose_enc is None:
                pred_pose_enc = pred_pose_enc_delta
            else:
                pred_pose_enc = pred_pose_enc + pred_pose_enc_delta

            # 激活 pose 编码 → 生成可用的姿态参数 (T, quaternion R, FOV)
            activated_pose = activate_pose(
                pred_pose_enc, trans_act=self.trans_act, quat_act=self.quat_act, fl_act=self.fl_act
            )
            pred_pose_enc_list.append(activated_pose)

        return pred_pose_enc_list


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    modulation 公式: x' = x * (1 + scale) + shift
    来自 DiT（Diffusion Transformer）设计，用于控制 LN 输出的分布
    """
    return x * (1 + scale) + shift
