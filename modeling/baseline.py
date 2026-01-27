import torch.nn as nn
from .backbones.resnet import ResNet50
from .amgn_head import AMGNHead

class BaselineAMGN(nn.Module):
    def __init__(self, num_classes, last_stride=1):
        super().__init__()
        self.backbone = ResNet50(last_stride=last_stride)
        # ResNet50 输出通道是 2048
        self.head = AMGNHead(in_channels=2048, num_classes=num_classes)

    def forward(self, x):
        # 提取特征图
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        feat_map = self.backbone.layer4(x)  # [B, 2048, H, W]
        # 进入 Head
        if self.training:
            # 接收 Head 返回的“抑制后的特征图” x_attended 用于计算 Loss
            cls_outputs, feats, x_attended = self.head(feat_map)
            # 返回抑制后的特征图给 Loss 计算
            return (cls_outputs, feats), x_attended
        else:
            return self.head(feat_map), feat_map