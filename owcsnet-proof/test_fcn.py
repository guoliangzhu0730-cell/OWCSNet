import torch
import torch.nn as nn
from torchvision.models.segmentation import fcn_resnet50 as _fcn


def fcn_resnet50(num_classes=2, pretrained_backbone=False):
    """包装 torchvision FCN: 返回纯 tensor, 暴露 backbone/classifier 供分组优化."""
    m = _fcn(num_classes=num_classes, pretrained=False)  # 从零训练, 与 U-Net(VGG) 基线一致

    class Wrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.backbone = m.backbone
            self.classifier = m.classifier

        def forward(self, x):
            return self.m(x)["out"]

    return Wrapper(m)


m = fcn_resnet50(num_classes=2).eval()
x = torch.randn(1, 3, 512, 512)
with torch.no_grad():
    out = m(x)
print("输出形状:", out.shape)
print("参数量:", round(sum(p.numel() for p in m.parameters())/1e6, 2), "M")
print("backbone 参数数:", sum(p.numel() for p in m.backbone.parameters())/1e6, "M")
print("classifier 参数数:", sum(p.numel() for p in m.classifier.parameters())/1e6, "M")
# 模拟 build_optimizer 分组
from types import SimpleNamespace
opt = torch.optim.SGD([
    {"params": m.backbone.parameters(), "lr": 0.1*0.01},
    {"params": m.classifier.parameters(), "lr": 0.01},
], lr=0.01, momentum=0.9, weight_decay=1e-4)
print("optimizer 分组 OK:", len(opt.param_groups))
