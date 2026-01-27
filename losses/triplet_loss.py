import torch
import torch.nn as nn


class TripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        # 【关键修复】: 混合精度训练下，inputs 是 float16
        # 必须转回 float32 才能进行稳定的距离计算，否则会报错或梯度爆炸
        inputs = inputs.float()

        n = inputs.size(0)

        # 1. 计算欧氏距离矩阵
        # dist = x^2 + y^2 - 2xy
        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()

        # addmm_ 对数据类型要求极严，这里现在全是 float32 了，安全！
        dist.addmm_(inputs, inputs.t(), beta=1, alpha=-2)

        # 2. 开根号 (为了数值稳定性，加个 epsilon)
        dist = dist.clamp(min=1e-12).sqrt()

        # 3. Hard Mining (挖掘最难样本)
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, _ = torch.max(dist * mask.float(), 1)
        dist_an, _ = torch.min(dist * (1 - mask.float()) + 1e6 * mask.float(), 1)

        # 4. 计算 Margin Loss
        y = torch.ones_like(dist_an)
        return self.ranking_loss(dist_an, dist_ap, y)