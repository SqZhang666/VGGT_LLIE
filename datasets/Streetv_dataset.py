import cv2
import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
import PIL.Image as Image
from torchvision import transforms

from util.util import RandomHorizontallyFlip, RandomVertivallyFlip


# 定义通用的图像预处理函数（复用核心逻辑）
def preprocess_image(img, target_size=518, divisor=14, mode="crop", crop_y=None):
    """
    单张图像预处理：缩放+倍数对齐+裁剪/填充+归一化
    crop_y: 传入裁剪起始位置，由 Dataset 控制（保证 low 和 GT 对齐）
    """
    img = img[:, :, ::-1].copy()  # BGR→RGB

    h, w = img.shape[:2]
    if mode == "pad":
        if w >= h:
            new_w = target_size
            new_h = round(h * (new_w / w) / divisor) * divisor
        else:
            new_h = target_size
            new_w = round(w * (new_h / h) / divisor) * divisor
    else:
        new_w = target_size
        new_h = round(h * (new_w / w) / divisor) * divisor

    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # ---❗ 裁剪不再随机，完全依赖 crop_y ---
    if mode == "crop" and new_h > target_size:
        if crop_y is None:
            raise ValueError("crop_y must be provided in crop mode for alignment!")
        img = img[crop_y:crop_y + target_size, :, :]

    if mode == "pad":
        curr_h, curr_w = img.shape[:2]
        h_pad = target_size - curr_h
        w_pad = target_size - curr_w
        if h_pad > 0 or w_pad > 0:
            pad_top = h_pad // 2
            pad_bottom = h_pad - pad_top
            pad_left = w_pad // 2
            pad_right = w_pad - pad_left
            img = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))

    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))

    return img



class TrainValDataset(Dataset):
    def __init__(self, dataroot=None, target_size=518, divisor=14, preprocess_mode="crop"):
        super().__init__()
        self.dir = dataroot
        self.target_size = target_size  # 模型输入基准尺寸
        self.divisor = divisor  # 尺寸倍数约束
        self.preprocess_mode = preprocess_mode  # crop/pad

        self.img_path, self.gt_path = os.path.join(self.dir, 'data_low'), os.path.join(self.dir, 'data_gt')
        with open(os.path.join(self.dir, 'streetv_list.txt'), 'r') as f:
            self.path_files = f.readlines()
        self.img_view_path1 = self.path_files[0::3]
        self.img_view_path2 = self.path_files[1::3]
        self.img_view_path3 = self.path_files[2::3]
        self.gt_view_path1 = self.path_files[0::3]
        self.gt_view_path2 = self.path_files[1::3]
        self.gt_view_path3 = self.path_files[2::3]

        assert (len(self.img_view_path1) == len(self.img_view_path2) == len(self.img_view_path3)), \
            'the dataset of %s does not match.' % self.dir
        self.dataset_size = len(self.img_view_path2[:100])
        print(f'Dataset size: {self.dataset_size} samples.')

        # 数据增强
        self.hflip, self.vflip = RandomHorizontallyFlip(), RandomVertivallyFlip()
        self.transform = transforms.Compose([transforms.ToTensor()])

    def __getitem__(self, index):
        img_name = self.img_view_path2[index % self.dataset_size].strip('\n').split('/')[-1]

        # 1. 读取多视角图像和GT（BGR格式）
        img_view1 = cv2.imread(os.path.join(self.img_path, self.img_view_path1[index % self.dataset_size].strip('\n')))
        img_view2 = cv2.imread(os.path.join(self.img_path, self.img_view_path2[index % self.dataset_size].strip('\n')))
        img_view3 = cv2.imread(os.path.join(self.img_path, self.img_view_path3[index % self.dataset_size].strip('\n')))
        normal_view1 = cv2.imread(os.path.join(self.gt_path, self.gt_view_path1[index % self.dataset_size].strip('\n')))
        normal_view2 = cv2.imread(os.path.join(self.gt_path, self.gt_view_path2[index % self.dataset_size].strip('\n')))
        normal_view3 = cv2.imread(os.path.join(self.gt_path, self.gt_view_path3[index % self.dataset_size].strip('\n')))

        # 2. 数据增强（随机水平/垂直翻转）
        img_view1, img_view2, img_view3, normal_view1, normal_view2, normal_view3 = self.hflip(img_view1, img_view2, img_view3, normal_view1, normal_view2, normal_view3)
        # 可选：添加随机垂直翻转（根据任务需求）
        # img_view1, img_view2, img_view3, normal_view = self.vflip(img_view1, img_view2, img_view3, normal_view)

        # 3. 统一预处理所有图像（训练阶段，随机裁剪）
        h, w, _ = img_view1.shape
        new_h = round(h * (self.target_size / w) / self.divisor) * self.divisor

        # 生成一次随机偏移（训练）或中心偏移（验证）
        if self.preprocess_mode == "crop" and new_h > self.target_size:
            if True:  # training dataset
                crop_y = random.randint(0, new_h - self.target_size)
            else:
                crop_y = (new_h - self.target_size) // 2
        else:
            crop_y = 0
        # 调用 preprocess，传入同一个 crop_y
        img_view1 = preprocess_image(img_view1, self.target_size, self.divisor, self.preprocess_mode, crop_y)
        img_view2 = preprocess_image(img_view2, self.target_size, self.divisor, self.preprocess_mode, crop_y)
        img_view3 = preprocess_image(img_view3, self.target_size, self.divisor, self.preprocess_mode, crop_y)
        normal_view1 = preprocess_image(normal_view1, self.target_size, self.divisor, self.preprocess_mode, crop_y)
        normal_view2 = preprocess_image(normal_view2, self.target_size, self.divisor, self.preprocess_mode, crop_y)
        normal_view3 = preprocess_image(normal_view3, self.target_size, self.divisor, self.preprocess_mode, crop_y)

        # 4. 堆叠多视角输入（保持原逻辑：3个view堆叠为(3, 3, H, W)）
        low_views = np.stack([img_view1, img_view2, img_view3], axis=0)
        normal_view = np.stack([normal_view1, normal_view2, normal_view3], axis=0)

        # 转换为tensor（可选：也可在collate_fn中统一转）
        low_views = torch.from_numpy(low_views).float()
        normal_view = torch.from_numpy(normal_view).float()

        sample = {'low_views': low_views, 'normal_view': normal_view, 'img_name': img_name}
        return sample

    def my_collate(self, batch):
        """
        自定义collate_fn：保证批量内所有样本尺寸统一（解决多尺度/裁剪后的尺寸不一致）
        """
        # 1. 提取batch中的数据
        low_views_list = [item['low_views'] for item in batch]
        normal_view_list = [item['normal_view'] for item in batch]
        img_names = [item['img_name'] for item in batch]

        # 2. 找到batch内最大的H和W（处理裁剪/缩放后的尺寸差异）
        max_h = max([v.shape[2] for v in low_views_list])
        max_w = max([v.shape[3] for v in low_views_list])

        # 3. 统一填充到最大尺寸（白色填充，值=1.0）
        padded_low_views = []
        padded_normal_views = []
        for lv, nv in zip(low_views_list, normal_view_list):
            # 填充low_views (3, 3, H, W)
            h_pad = max_h - lv.shape[2]
            w_pad = max_w - lv.shape[3]
            if h_pad > 0 or w_pad > 0:
                pad_top = h_pad // 2
                pad_bottom = h_pad - pad_top
                pad_left = w_pad // 2
                pad_right = w_pad - pad_left
                # 对最后两个维度（H/W）填充
                lv = torch.nn.functional.pad(
                    lv, (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant", value=1.0
                )
                nv = torch.nn.functional.pad(
                    nv, (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant", value=1.0
                )
            padded_low_views.append(lv)
            padded_normal_views.append(nv)

        # 4. 堆叠为批量tensor
        low_views_batch = torch.stack(padded_low_views, dim=0)  # (B, 3, 3, H, W)
        normal_view_batch = torch.stack(padded_normal_views, dim=0)  # (B, 3, H, W)

        return {
            'low_views': low_views_batch,
            'normal_view': normal_view_batch,
            'img_name': img_names
        }

    def __len__(self):
        return self.dataset_size


class TestDataset(Dataset):
    def __init__(self, dataroot=None, target_size=518, divisor=14, preprocess_mode="pad"):
        super().__init__()
        self.dir = dataroot
        self.target_size = target_size
        self.divisor = divisor
        self.preprocess_mode = preprocess_mode  # 测试阶段优先pad，保留全量信息

        self.img_path, self.gt_path = os.path.join(self.dir, 'data_low'), os.path.join(self.dir, 'data_gt')
        with open(os.path.join(self.dir, 'streetv_list.txt'), 'r') as f:
            self.path_files = f.readlines()
        self.img_view_path1 = self.path_files[0::3]
        self.img_view_path2 = self.path_files[1::3]
        self.img_view_path3 = self.path_files[2::3]
        self.gt_view_path1 = self.path_files[0::3]
        self.gt_view_path2 = self.path_files[1::3]
        self.gt_view_path3 = self.path_files[2::3]

        assert (len(self.img_view_path1) == len(self.img_view_path2) == len(self.img_view_path3)), \
            'the dataset of %s does not match.' % self.dir
        self.dataset_size = len(self.img_view_path2)

    def __getitem__(self, index):
        img_name = self.img_view_path2[index % self.dataset_size].strip('\n')

        # 1. 读取图像（测试阶段不做数据增强）
        img_view1 = cv2.imread(os.path.join(self.img_path, self.img_view_path1[index % self.dataset_size].strip('\n')))
        img_view2 = cv2.imread(os.path.join(self.img_path, self.img_view_path2[index % self.dataset_size].strip('\n')))
        img_view3 = cv2.imread(os.path.join(self.img_path, self.img_view_path3[index % self.dataset_size].strip('\n')))
        normal_view1 = cv2.imread(os.path.join(self.gt_path, self.gt_view_path1[index % self.dataset_size].strip('\n')))
        normal_view2 = cv2.imread(os.path.join(self.gt_path, self.gt_view_path2[index % self.dataset_size].strip('\n')))
        normal_view3 = cv2.imread(os.path.join(self.gt_path, self.gt_view_path3[index % self.dataset_size].strip('\n')))

        # 2. 预处理（测试阶段，中心裁剪/填充，无随机）
        img_view1 = preprocess_image(img_view1, self.target_size, self.divisor, self.preprocess_mode, is_train=False)
        img_view2 = preprocess_image(img_view2, self.target_size, self.divisor, self.preprocess_mode, is_train=False)
        img_view3 = preprocess_image(img_view3, self.target_size, self.divisor, self.preprocess_mode, is_train=False)
        normal_view1 = preprocess_image(normal_view1, self.target_size, self.divisor, self.preprocess_mode,is_train=False)
        normal_view2 = preprocess_image(normal_view2, self.target_size, self.divisor, self.preprocess_mode,is_train=False)
        normal_view3 = preprocess_image(normal_view3, self.target_size, self.divisor, self.preprocess_mode,is_train=False)

        # 3. 堆叠多视角输入
        low_views = np.stack([img_view1, img_view2, img_view3], axis=0)
        normal_view = np.stack([normal_view1, normal_view2, normal_view3], axis=0)

        # 转换为tensor
        low_views = torch.from_numpy(low_views).float()
        normal_view = torch.from_numpy(normal_view).float()

        sample = {'low_views': low_views, 'normal_view': normal_view, 'img_name': img_name}
        return sample

    def __len__(self):
        return self.dataset_size