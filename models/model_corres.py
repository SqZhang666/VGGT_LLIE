import torch
import os, time, cv2
import numpy as np
from collections import OrderedDict

# from models.network_corres import Network
from vggt.models.VGGT_LLIE import VGGT_LLIE_v2 as VGGT_LLIE
from util.util import check_path
from pytorch_msssim import SSIM
import torchvision.models as models
import torch.nn as nn
class VGG16FeatureExtractor(nn.Module):
    """
    提取 VGG16 中间层特征
    """
    def __init__(self, layer_ids=(3, 8, 15, 22)):
        """
        layer_ids:
            3  -> relu1_2
            8  -> relu2_2
            15 -> relu3_3
            22 -> relu4_3
        """
        super().__init__()
        vgg16 = models.vgg16(pretrained=True)
        features = vgg16.features

        self.layers = nn.ModuleList()
        prev = 0
        for i in layer_ids:
            self.layers.append(nn.Sequential(*features[prev:i+1]))
            prev = i + 1

        # 冻结参数
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats


class PerceptualLoss(nn.Module):
    def __init__(
        self,
        layer_weights=(1.0, 1.0, 1.0, 1.0),
        loss_type='l1'
    ):
        super().__init__()

        self.vgg = VGG16FeatureExtractor()
        self.layer_weights = layer_weights

        if loss_type == 'l1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'l2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError("loss_type must be 'l1' or 'l2'")

        # ImageNet mean/std
        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def normalize(self, x):
        """
        x: [0, 1] RGB
        """
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        """
        pred / target: (B, 3, H, W), range [0,1]
        """
        # 防止数值异常
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)

        pred = self.normalize(pred)
        target = self.normalize(target)

        pred_feats = self.vgg(pred)
        target_feats = self.vgg(target)

        loss = 0.0
        for w, f_pred, f_gt in zip(
            self.layer_weights, pred_feats, target_feats
        ):
            loss += w * self.criterion(f_pred, f_gt.detach())

        return loss

class Model_VGGT():
    def __init__(self, opt):
        self.opt = opt
        self.model_names = ['G']
        self.loss_names = ['L1_enhance', 'ssim_enhance', 'L1_images_', 'ssim_images_', 'perceptual_enhance']
        # self.visual_names = ['out1_a', 'out1_b', 'out2_a', 'out2_b', 'out3_a', 'out3_b', 'normal_view']
        # self.log_file = os.path.join(self.opt.checkpoints, 'loss_log.txt')
        # with open(self.log_file, 'a') as log_file:
        #     now = time.strftime('%c')
        #     log_file.write('================ Training Loss (%s) ================\n' % now)

        # define networks
        self.netG = VGGT_LLIE().cuda()
        # self.get_gradient = ImageGradient(gpu_ids=[0]).cuda()

        # define loss functions
        self.criterion_L1 = torch.nn.L1Loss().cuda()
        self.criterion_L2 = torch.nn.MSELoss().cuda()
        self.criterion_ssim = SSIM().cuda()
        self.criterion_perceptual = PerceptualLoss().cuda()

        # initialize optimizer
        self.optimizer = torch.optim.Adam(self.netG.parameters(), lr=0.00005, betas=(0.9, 0.999))
        self.lr = self.optimizer.param_groups[0]['lr']

        self.current_epoch = 0

    def set_input(self, low_views, normal_view):
        self.low_views = low_views.cuda()
        self.normal_view = normal_view.cuda()
        # import matplotlib.pyplot as plt
        # import torchvision.transforms.functional as TF
        # inp = self.low_views[0, 0]  # shape = (3, H, W)，RGB
        # gt = self.normal_view[0, 0]  # shape = (3, H, W)
        # plt.subplot(1, 2, 1)
        # plt.title("Input (view 0)")
        # plt.imshow(TF.to_pil_image(inp.cpu()))
        #
        # plt.subplot(1, 2, 2)
        # plt.title("GT (view 0)")
        # plt.imshow(TF.to_pil_image(gt.cpu()))
        #
        # plt.show()

    def optimize_parameters(self):
        # forward
        # print(self.low_views.shape)
        self.predictions = self.netG(self.low_views)
        self.ehance_images = self.predictions["enhance_images"]
        self.images_ = self.predictions["images_"]
        # print(self.ehance_images.min(), self.ehance_images.max())
        # print(self.ehance_images.shape)
        S = self.ehance_images.shape[1]
        self.optimizer.zero_grad()
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
        # loss
        self.loss_L1_enhance = 0.0
        self.loss_L1_images_ = 0.0
        self.loss_ssim_enhance = 0.0
        self.loss_ssim_images_ = 0.0
        self.loss_perceptual_enhance = 0.0
        for i in range(S):
            self.loss_L1_enhance += self.criterion_L1(self.ehance_images[:, i, ...], self.normal_view[:, i, ...])
            # self.loss_L2 += self.criterion_L2(self.ehance_images[:, i, ...], self.normal_view[:, i, ...])
            # visuals["enhance_images"][0]
            self.loss_ssim_enhance += (1 - self.criterion_ssim(self.ehance_images[:, i, ...].to(torch.float32), self.normal_view[:, i, ...].to(torch.float32))) * 10
            self.loss_perceptual_enhance += self.criterion_perceptual(self.ehance_images[:, i, ...], self.normal_view[:, i, ...])
            # self.loss_L1_images_ += self.criterion_L1(self.images_[:, i, ...], self.normal_view[:, i, ...])
            # self.loss_ssim_images_ += (1 - self.criterion_ssim(self.images_[:, i, ...].to(torch.float32), self.normal_view[:, i, ...].to(torch.float32))) * 10
        #
        # self.loss_L1_enhance /= S
        # self.loss_L1_images_ /= S
        # self.loss_ssim_enhance /= S
        # self.loss_ssim_images_ /= S
        # self.loss_perceptual_enhance /= S

        # if self.current_epoch == 1:  # 第一个epoch：只优化images_
        #     total_loss = self.loss_L1_images_ + self.loss_ssim_images_
        # else:  # 第二个epoch及以后：加入enhance分支
        #     total_loss = self.loss_L1_images_ + self.loss_ssim_images_ + self.loss_L1_enhance + self.loss_ssim_enhance
        self.loss_perceptual_enhance = self.loss_perceptual_enhance * 0.15
        total_loss = self.loss_L1_enhance + self.loss_ssim_enhance + self.loss_perceptual_enhance
        # total_loss = self.loss_L1
        total_loss.backward()
        self.optimizer.step()
        self.lr = self.optimizer.param_groups[0]['lr']
        # torch.cuda.empty_cache()

    def test(self):
        self.netG.eval()
        with torch.no_grad():
            self.predictions = self.netG(self.low_views)
        self.netG.train()

    def get_current_losses(self):
        error_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                error_ret[name] = float(getattr(self, 'loss_' + name))
        return error_ret

    def get_current_visuals(self):
        # visual_ret = OrderedDict()
        # for visual in self.visual_names:
        #     if isinstance(visual, str):
        #         visual_ret[visual] = getattr(self, visual)
        # return visual_ret
        return self.predictions

    def print_current_losses(self, epoch, iters, losses, writer, logger, total_iters):
        # message = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        message = '(epoch: %d, iters: %d, lr: %.6f) ' % (epoch, iters, self.lr)
        for k, v in losses.items():
            message += '%s: %.5f ' % (k, v)
            if 'L1' in k:
                writer.add_scalar('Loss_L1/' + k, v, total_iters)
            elif 'ssim' in k:
                writer.add_scalar('Loss_ssim/' + k, v, total_iters)
        logger.info(message)

    def save_networks(self, epoch):
        save_dir = check_path(os.path.join(self.opt.checkpoints, 'model_vggt_llie'))
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (epoch, name)
                save_path = os.path.join(save_dir, save_filename)
                net = getattr(self, 'net' + name)
                if torch.cuda.is_available():
                    torch.save(net.cpu().state_dict(), save_path)
                    net.cuda()
                else:
                    torch.save(net.state_dict(), save_path)

    def adjust_learning_rate(self, epoch):
        # lr = 0.0001 if epoch <= 0 else 0.00005
        if 0<=epoch<=1:
            lr = 0.00005
        elif 1<epoch<=3:
            lr = 0.000025
        else:
            lr = 0.00001
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

class Model():
    def __init__(self, opt):
        self.opt = opt
        self.model_names = ['G']
        self.loss_names = ['L1_out1_a', 'L1_out1_b', 'L1_out2_a', 'L1_out2_b', 'L1_out3_a', 'L1_out3_b',
                           'ssim_out1_a', 'ssim_out1_b', 'ssim_out2_a', 'ssim_out2_b', 'ssim_out3_a', 'ssim_out3_b']
        self.visual_names = ['out1_a', 'out1_b', 'out2_a', 'out2_b', 'out3_a', 'out3_b', 'normal_view']
        # self.log_file = os.path.join(self.opt.checkpoints, 'loss_log.txt')
        # with open(self.log_file, 'a') as log_file:
        #     now = time.strftime('%c')
        #     log_file.write('================ Training Loss (%s) ================\n' % now)

        # define networks
        self.netG = Network().cuda()
        # self.get_gradient = ImageGradient(gpu_ids=[0]).cuda()

        # define loss functions
        self.criterion_L1 = torch.nn.L1Loss().cuda()
        self.criterion_ssim = SSIM().cuda()

        # initialize optimizer
        self.optimizer = torch.optim.Adam(self.netG.parameters(), lr=0.0002, betas=(0.9, 0.999))
        self.lr = self.optimizer.param_groups[0]['lr']

    def set_input(self, low_views, normal_view):
        self.low_views = low_views.cuda()
        self.normal_view = normal_view.cuda()

    def optimize_parameters(self):
        # forward
        self.out1_a, self.out1_b, self.out2_a, self.out2_b, self.out3_a, self.out3_b = self.netG(self.low_views)
        self.optimizer.zero_grad()
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
        # loss
        self.loss_L1_out1_a = self.criterion_L1(self.out1_a, self.normal_view)
        self.loss_L1_out1_b = self.criterion_L1(self.out1_b, self.normal_view)
        self.loss_L1_out2_a = self.criterion_L1(self.out2_a, self.normal_view)
        self.loss_L1_out2_b = self.criterion_L1(self.out2_b, self.normal_view)
        self.loss_L1_out3_a = self.criterion_L1(self.out3_a, self.normal_view)
        self.loss_L1_out3_b = self.criterion_L1(self.out3_b, self.normal_view)

        self.loss_ssim_out1_a = 1 - self.criterion_ssim(self.out1_a, self.normal_view)
        self.loss_ssim_out1_b = 1 - self.criterion_ssim(self.out1_b, self.normal_view)
        self.loss_ssim_out2_a = 1 - self.criterion_ssim(self.out2_a, self.normal_view)
        self.loss_ssim_out2_b = 1 - self.criterion_ssim(self.out2_b, self.normal_view)
        self.loss_ssim_out3_a = 1 - self.criterion_ssim(self.out3_a, self.normal_view)
        self.loss_ssim_out3_b = 1 - self.criterion_ssim(self.out3_b, self.normal_view)

        # fusion_gradient_x, fusion_gradient_y = self.get_gradient(self.fusion_out)
        # gt_gradient_x, gt_gradient_y = self.get_gradient(self.gt)
        # self.loss_gradient = self.criterion_L1(fusion_gradient_x, gt_gradient_x) + self.criterion_L1(fusion_gradient_y, gt_gradient_y)

        total_loss = self.loss_L1_out1_a + self.loss_L1_out1_b + self.loss_L1_out2_a + self.loss_L1_out2_b + \
                     self.loss_L1_out3_a + self.loss_L1_out3_b + \
                     self.loss_ssim_out1_a + self.loss_ssim_out1_b + self.loss_ssim_out2_a + self.loss_ssim_out2_b + \
                     self.loss_ssim_out3_a + self.loss_ssim_out3_b
        total_loss.backward()
        self.optimizer.step()
        self.lr = self.optimizer.param_groups[0]['lr']
        # torch.cuda.empty_cache()

    def test(self):
        self.netG.eval()
        with torch.no_grad():
            self.out1_a, self.out1_b, self.out2_a, self.out2_b, self.out3_a, self.out3_b = self.netG(self.low_views)
        self.netG.train()

    def get_current_losses(self):
        error_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                error_ret[name] = float(getattr(self, 'loss_' + name))
        return error_ret

    def get_current_visuals(self):
        visual_ret = OrderedDict()
        for visual in self.visual_names:
            if isinstance(visual, str):
                visual_ret[visual] = getattr(self, visual)
        return visual_ret

    def print_current_losses(self, epoch, iters, losses, writer, logger, total_iters):
        # message = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        message = '(epoch: %d, iters: %d, lr: %.6f) ' % (epoch, iters, self.lr)
        for k, v in losses.items():
            message += '%s: %.5f ' % (k, v)
            if 'L1' in k:
                writer.add_scalar('Loss_L1/' + k, v, total_iters)
            elif 'ssim' in k:
                writer.add_scalar('Loss_ssim/' + k, v, total_iters)
        logger.info(message)

    def save_networks(self, epoch):
        save_dir = check_path(os.path.join(self.opt.checkpoints, 'model_v2_corres_alpha085_maskavgp_att'))
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (epoch, name)
                save_path = os.path.join(save_dir, save_filename)
                net = getattr(self, 'net' + name)
                if torch.cuda.is_available():
                    torch.save(net.cpu().state_dict(), save_path)
                    net.cuda()
                else:
                    torch.save(net.state_dict(), save_path)

    def adjust_learning_rate(self, epoch):
        lr = 0.0002 if epoch <= 200 else 0.00001
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr