import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class IBN(nn.Module):
    """
    IBN-Net 核心模块 (Instance-Batch Normalization)
    将通道分为两半：
    - 一半过 Instance Norm (学习风格无关特征，提升泛化性)
    - 一半过 Batch Norm (保留判别性特征)
    """

    def __init__(self, planes):
        super(IBN, self).__init__()
        self.half = int(planes / 2)
        half = self.half

        # IN (Instance Normalization) - 学习仿射变换参数 (affine=True)
        self.IN = nn.InstanceNorm2d(half, affine=True)
        # BN (Batch Normalization)
        self.BN = nn.BatchNorm2d(planes - half)

    def forward(self, x):
        # 沿通道维度 (dim=1) 切分
        split = torch.split(x, self.half, 1)

        # 分别处理
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())

        # 拼接回原维度
        out = torch.cat((out1, out2), 1)
        return out


def ResNet50(pretrained=True, last_stride=1):
    """
    构建 ResNet50-IBN-a 模型
    """
    # 1. 加载标准 ResNet50 及其权重
    if pretrained:
        weights = ResNet50_Weights.IMAGENET1K_V1
    else:
        weights = None

    model = models.resnet50(weights=weights)

    # 2. 【核心修改】将 ResNet50 改造为 IBN-Net (IBN-a)
    # IBN-a 策略：仅在 Layer1, Layer2, Layer3 中应用 IBN
    # Layer4 保留标准 BN，以防破坏高层语义特征
    for layer in [model.layer1, model.layer2, model.layer3]:
        for block in layer:
            # IBN-a 替换位置：Bottleneck 的第一个归一化层 (bn1)
            # 获取原有的 planes (通道数)
            planes = block.bn1.num_features

            # 创建 IBN 层
            ibn = IBN(planes)

            # --- 权重迁移 (这也是免费午餐的关键) ---
            # 将原 bn1 的权重切分给 IN 和 BN，避免重新初始化
            if pretrained and block.bn1.weight is not None:
                half = planes // 2

                # 迁移 weight 和 bias
                ibn.IN.weight.data = block.bn1.weight.data[:half].clone()
                ibn.IN.bias.data = block.bn1.bias.data[:half].clone()

                ibn.BN.weight.data = block.bn1.weight.data[half:].clone()
                ibn.BN.bias.data = block.bn1.bias.data[half:].clone()

                # 迁移 running_mean 和 running_var (仅 BN 需要)
                ibn.BN.running_mean = block.bn1.running_mean[half:].clone()
                ibn.BN.running_var = block.bn1.running_var[half:].clone()

            # 替换模型中的 bn1
            block.bn1 = ibn

    # 3. 修改最后一步步长 (Last Stride)
    if last_stride == 1:
        model.layer4[0].downsample[0].stride = (1, 1)
        model.layer4[0].conv2.stride = (1, 1)

    return model