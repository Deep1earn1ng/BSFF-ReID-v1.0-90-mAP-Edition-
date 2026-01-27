import torch
import torch.nn as nn


class BackgroundSuppressionLoss(nn.Module):
    def __init__(self, sigma=0.5):
        super(BackgroundSuppressionLoss, self).__init__()
        self.sigma = sigma

    def forward(self, feature_map):
        """
        输入: 经过 Spatial Attention 抑制后的特征图 [B, C, H, W]
        目标: 进一步约束高激活区域集中在中心，惩罚边缘的高激活
        """
        B, C, H, W = feature_map.shape

        # 【修改点】使用平方和(能量)来代表激活强度，比 mean 更准确
        # normalize 到 0-1 之间，防止 loss 数值过大
        activation = torch.sum(torch.pow(feature_map, 2), dim=1)

        # 简单的 Min-Max 归一化，确保每张图的激活值在 0-1
        view_act = activation.view(B, -1)
        act_min = view_act.min(dim=1, keepdim=True)[0].view(B, 1, 1)
        act_max = view_act.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        activation = (activation - act_min) / (act_max - act_min + 1e-6)

        # 2. 生成高斯 Mask (保持不变)
        y = torch.linspace(-1, 1, H).view(H, 1).expand(H, W)
        x = torch.linspace(-1, 1, W).view(1, W).expand(H, W)
        dist = torch.sqrt(x ** 2 + y ** 2)

        # 边缘 Mask：中心为0，边缘为1
        mask = 1 - torch.exp(- (dist ** 2) / (2 * self.sigma ** 2))
        mask = mask.to(feature_map.device)

        # 3. 计算 Loss
        # 如果边缘区域 (mask接近1) 依然有高激活 (activation接近1)，Loss 就会很大
        loss = torch.mean(activation * mask)

        return loss