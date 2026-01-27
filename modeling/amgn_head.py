import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. 保持 GeM 不变
class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)


# --- 【新增】 显式背景抑制模块 (Spatial Attention) ---
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # 能够聚合通道信息，生成空间掩码
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 1. 通道维度的最大池化和平均池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # 2. 拼接
        x_cat = torch.cat([avg_out, max_out], dim=1)
        # 3. 卷积 + Sigmoid 生成 Mask (0~1)
        mask = self.sigmoid(self.conv1(x_cat))
        # 4. 特征加权 (背景抑制)
        return x * mask, mask


class AMGNHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # --- 【新增】 空间注意力层 ---
        self.sa = SpatialAttention()

        # --- Global Branch ---
        self.global_pool = GeM()
        self.global_bn = nn.BatchNorm1d(in_channels)
        self.global_classifier = nn.Linear(in_channels, num_classes, bias=False)
        self.global_bn.bias.requires_grad_(False)

        # --- Part Branch ---
        self.part_pool = nn.AdaptiveAvgPool2d((2, 1))
        self.part_bn = nn.BatchNorm1d(in_channels)
        self.part_classifier = nn.Linear(in_channels, num_classes, bias=False)
        self.part_bn.bias.requires_grad_(False)

        # --- 【新增】融合层的 BN (用于 Inference 时的特征归一化) ---
        # 这一步对于提升检索性能至关重要 (BNNeck Trick)
        # 拼接后的维度: Global(2048) + Part1(2048) + Part2(2048) = 6144
        self.fusion_bn = nn.BatchNorm1d(in_channels * 3)
        self.fusion_bn.bias.requires_grad_(False)

    def forward(self, x):
        # x shape: [B, 2048, H, W]

        # 1. 【核心修改】先通过注意力模块进行“背景抑制”
        x_attended, mask = self.sa(x)

        # 2. Global Features (使用抑制后的特征)
        xg = self.global_pool(x_attended)
        xg = xg.view(xg.shape[0], -1)
        xg_bn = self.global_bn(xg)

        # 3. Part Features (使用抑制后的特征)
        xp = self.part_pool(x_attended)

        xp1 = xp[:, :, 0, 0]
        xp2 = xp[:, :, 1, 0]
        xp1_bn = self.part_bn(xp1)
        xp2_bn = self.part_bn(xp2)

        if self.training:
            cls_g = self.global_classifier(xg_bn)
            cls_p1 = self.part_classifier(xp1_bn)
            cls_p2 = self.part_classifier(xp2_bn)

            # 返回:
            # 1. 分类logits (用于 CrossEntropy Loss)
            # 2. BN前的特征 (用于 Triplet Loss, 遵循 Bag of Tricks)
            # 3. 抑制后的特征图 (用于 Background Suppression Loss)
            return [cls_g, cls_p1, cls_p2], [xg, xp1, xp2], x_attended
        else:
            # Inference: 特征融合
            # 拼接 -> 通过 Fusion BN -> 归一化 (这一步能显著提升 mAP)
            feat_fusion = torch.cat([xg_bn, xp1_bn, xp2_bn], dim=1)
            return self.fusion_bn(feat_fusion)