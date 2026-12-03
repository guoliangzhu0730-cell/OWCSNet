import torch.nn as nn
import torch.nn.functional as F
import torch 

class FocalLoss(nn.Module):
    """
    Focal Loss（常用于类别不均衡）：
      FL = alpha * (1 - pt)^gamma * CE
    - pt = exp(-CE) 代表预测为真类的概率（近似）
    - gamma 越大：越强调“难样本”
    - ignore_index：忽略某些像素（VOC常用 255 表示 ignore）

    main.py 中 opts.loss_type == 'focal_loss' 时会用它
    """
    def __init__(self, alpha=1, gamma=0, size_average=True, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.size_average = size_average

    def forward(self, inputs, targets):
        """
        inputs: (N, C, H, W) logits
        targets: (N, H, W) 标签（每个像素一个类别 id）
        """
        # 逐像素 CE，先不做 mean/sum（reduction='none'）
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none', ignore_index=self.ignore_index)

        # pt = exp(-CE)
        pt = torch.exp(-ce_loss)

        # focal reweight：难样本（pt 小）权重更大
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss

        # size_average=True：取 mean；否则 sum
        if self.size_average:
            return focal_loss.mean()
        else:
            return focal_loss.sum()


class DiceLoss(nn.Module):
    """Dice 损失: 1 - mean(Dice per class). 抗类不均衡."""
    def __init__(self, smooth=1.0, ignore_index=255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        probs = torch.softmax(inputs, dim=1)
        mask = targets.ne(self.ignore_index).float()
        tgt = targets.clamp(min=0)
        oh = torch.zeros_like(probs).scatter_(1, tgt.unsqueeze(1), 1.0)
        probs = probs * mask.unsqueeze(1)
        oh = oh * mask.unsqueeze(1)
        inter = (probs * oh).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + oh.sum(dim=(0, 2, 3))
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class IoULoss(nn.Module):
    """IoU 损失: 1 - mean(IoU per class). 直接优化交并比."""
    def __init__(self, smooth=1.0, ignore_index=255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        probs = torch.softmax(inputs, dim=1)
        mask = targets.ne(self.ignore_index).float()
        tgt = targets.clamp(min=0)
        oh = torch.zeros_like(probs).scatter_(1, tgt.unsqueeze(1), 1.0)
        probs = probs * mask.unsqueeze(1)
        oh = oh * mask.unsqueeze(1)
        inter = (probs * oh).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + oh.sum(dim=(0, 2, 3)) - inter
        iou = (inter + self.smooth) / (union + self.smooth)
        return 1 - iou.mean()


class WeightedCELoss(nn.Module):
    """加权交叉熵 (WCE): 对少数/难类加权."""
    def __init__(self, class_weight=(1.0, 2.0), ignore_index=255):
        super().__init__()
        self.class_weight = torch.tensor(class_weight, dtype=torch.float32)
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        # 关键: 把 weight 移到 inputs 所在设备, 避免 CPU/GPU 不匹配
        return F.cross_entropy(inputs, targets,
                               weight=self.class_weight.to(inputs.device),
                               ignore_index=self.ignore_index)


class CombinedLoss(nn.Module):
    """组合损失: 各分量加权求和. comps ∈ {wce,dice,iou}."""
    def __init__(self, comps, weights, class_weight=(1.0, 2.0), ignore_index=255):
        super().__init__()
        self.losses = []
        for name, wt in zip(comps, weights):
            if name == "wce":
                l = WeightedCELoss(class_weight, ignore_index)
            elif name == "dice":
                l = DiceLoss(ignore_index=ignore_index)
            elif name == "iou":
                l = IoULoss(ignore_index=ignore_index)
            else:
                raise ValueError(f"unknown component {name}")
            self.losses.append((wt, l))

    def forward(self, inputs, targets):
        return sum(w * l(inputs, targets) for w, l in self.losses)
