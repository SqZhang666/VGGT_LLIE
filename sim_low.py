import numpy as np
import cv2
import os
import scipy.io
import math
import skimage.color
import random
# 假设 Demosaicing_malvar2004 模块可用
from Demosaicing_malvar2004 import demosaicing_CFA_Bayer_Malvar2004


class ISP:
    def __init__(self, curve_path='./'):
        # --- 初始化 CRF 和颜色矩阵 (略，假设与您提供的代码相同) ---
        filename = os.path.join(curve_path, '201_CRF_data.mat')
        CRFs = scipy.io.loadmat(filename)
        self.I = CRFs['I']
        self.B = CRFs['B']
        filename = os.path.join(curve_path, 'dorfCurvesInv.mat')
        inverseCRFs = scipy.io.loadmat(filename)
        self.I_inv = inverseCRFs['invI']
        self.B_inv = inverseCRFs['invB']
        self.xyz2cam_all = np.array([[1.0234, -0.2969, -0.2266, -0.5625, 1.6328, -0.0469, -0.0703, 0.2188, 0.6406]
                                        , [-0.4782, 1.3016, 0.1933, -0.613, 1.3513, 0.2906, -0.1564, 0.2151, 0.7183]
                                     # 修正了第二行，使其完整
                                        , [0.838, -0.263, -0.0639, -0.2887, 1.0725, 0.2496, -0.0627, 0.1427, 0.5438]
                                        , [0.6596, -0.2079, -0.0562, 0.4913, -0.0541, -0.0202, -0.097, 0.1581, 0.5181]]
                                    # 修正了第四行，使其完整
                                    )
        # --- 辅助方法 (略，假设与您提供的代码相同: ICRF_Map, CRF_Map, RGB2XYZ, XYZ2RGB, apply_cmatrix, etc.) ---

    # --- 辅助方法 (为了代码可运行，简化了部分方法，真实实现请使用您提供的完整代码) ---
    def BGR2RGB(self, img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def RGB2BGR(self, img):
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def RGB2XYZ(self, img):
        return skimage.color.rgb2xyz(img)

    def XYZ2RGB(self, img):
        return skimage.color.xyz2rgb(img)

    # 假设 ICRF_Map 和 CRF_Map 已经实现
    def ICRF_Map(self, img, index=0):
        # 实际代码使用查找表，此处为占位符
        return img

    def CRF_Map(self, img, index=0):
        # 实际代码使用查找表，此处为占位符
        return img

        # 假设 XYZ2CAM, CAM2XYZ, mosaic_bayer, WB_Mask, Demosaic, find 等方法已经实现

    # -----------------------------------------------------------
    # 公式 (1) 的核心实现：模拟低光曝光/对比度
    # -----------------------------------------------------------
    def apply_low_light_exposure(self, image_np):
        """
        实现论文公式(1)的低光曝光和对比度变换。
        应用于线性域的图像（如 Raw 域或线性 RGB 域）。
        """
        # 1. 随机采样参数: α ~ U(0.9, 1), β ~ U(0.5, 1), γ ~ U(1.5, 5)
        # 注意：这里我们使用 np.random.uniform
        alpha = np.random.uniform(0.9, 1.0)
        beta = np.random.uniform(0.5, 1.0)
        gamma = np.random.uniform(1.5, 5.0)

        # 2. 应用变换：I_out = beta * (alpha * I_in)^gamma
        transformed_image = image_np.astype(np.float32)

        # 线性变换 (alpha)
        transformed_image = alpha * transformed_image

        # 伽马变换
        # 由于我们是在线性 Raw 域操作，这里是模拟相机曝光不足时 Raw 数据的非线性衰减
        transformed_image = np.power(transformed_image, gamma)

        # 线性变换 (beta)
        transformed_image = beta * transformed_image

        # 裁剪到 [0, 1] 范围
        transformed_image = np.clip(transformed_image, 0.0, 1.0)

        self.exposure_params = {'alpha': alpha, 'beta': beta, 'gamma': gamma}

        return transformed_image

    # -----------------------------------------------------------
    # 公式 (1) + 公式 (2) 结合实现
    # -----------------------------------------------------------
    def cbdnet_synthesize_low_light_noise(self, img):
        """
        合成包含低光曝光和真实泊松-高斯噪声的图像。
        流程：逆ISP -> 模拟低光曝光 -> 加噪 -> 正ISP。
        """
        img_rgb = img

        # --- INVERSE ISP PROCESS ---
        icrf_index = random.randint(0, 200)
        img_L = self.ICRF_Map(img_rgb, index=icrf_index)
        img_XYZ = self.RGB2XYZ(img_L)
        img_Cam = self.XYZ2CAM(img_XYZ, M_xyz2cam=0)

        # Mosaic & Inverse White Balance
        pattern_index = random.randint(0, 3)
        patterns = ['GRBG', 'RGGB', 'GBRG', 'BGGR']
        pattern = patterns[pattern_index]
        self.pattern = pattern
        img_mosaic_clean = self.mosaic_bayer(img_Cam, pattern=pattern)

        min_fc, max_fc = 0.75, 1
        self.fr_now = random.uniform(min_fc, max_fc)
        self.fb_now = random.uniform(min_fc, max_fc)
        wb_mask = self.WB_Mask(img_mosaic_clean, pattern, self.fr_now, self.fb_now)

        # 获得干净的 Raw 辐照度图像 (L_clean)
        L_clean_raw = img_mosaic_clean * wb_mask

        # -----------------------------------------------------
        # STEP 1: 模拟低光曝光 (公式 1 的核心功能应用于线性 Raw 域 L_clean)
        # -----------------------------------------------------
        L_low_light = self.apply_low_light_exposure(L_clean_raw)

        # -----------------------------------------------------
        # STEP 2: 添加泊松-高斯噪声 (公式 2 的核心功能应用于 L_low_light)
        # -----------------------------------------------------
        # 注：cbdnet的 add_PG_noise 默认对 L_low_light (img) 添加 n(L_low_light)
        L_low_light_noisy = self.add_PG_noise(L_low_light)

        # --- ISP PROCESS ---

        # 1. White Balance (正向)
        wb_mask_inv = self.WB_Mask(L_low_light_noisy, pattern, 1 / self.fr_now, 1 / self.fb_now)
        img_mosaic_noise_wb = L_low_light_noisy * wb_mask_inv
        img_mosaic_noise_wb = np.clip(img_mosaic_noise_wb, 0, 1)

        # 2. Demosaic
        img_demosaic_noise = self.Demosaic(img_mosaic_noise_wb, pattern=self.pattern)

        # 3. Color Correction
        img_IXYZ = self.CAM2XYZ(img_demosaic_noise, M_xyz2cam=self.M_xyz2cam)
        img_IL = self.XYZ2RGB(img_IXYZ)

        # 4. Tone Mapping
        img_Irgb_final = self.CRF_Map(img_IL, index=icrf_index)

        # 返回：低光带噪图像，以及它的低光干净版本 (可选用于计算损失)
        return L_low_light, img_Irgb_final

    # --- 其他辅助方法和 cbdnet_noise_generate_raw 保持不变 ---