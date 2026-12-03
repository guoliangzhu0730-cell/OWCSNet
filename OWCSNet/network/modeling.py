from .utils import IntermediateLayerGetter
from ._deeplab import DeepLabHeadV3Plus, DeepLabV3Plus
from .backbone import resnet, mobilenetv2, xception
from .unet_mobilenet import UnetMobileNet
from .unet_resnet import UnetResNet
from .unet_vgg import UnetVGG
from .swin_unet import SwinUnet
from .unetpp_resnet import UnetPlusPlusResNet
from .transunet import TransUNet


def _segm_resnet(backbone_name, num_classes, output_stride, pretrained_backbone, use_haam=False):
    """
    构建 ResNet backbone 的 DeepLabV3+。

    output_stride(OS) 的实现要点：
    - OS=16：只取消 layer4 的 stride=2（用 dilation 替代） -> replace_stride_with_dilation=[False, False, True]
    - OS=8 ：取消 layer3/layer4 的 stride=2（用 dilation 替代） -> replace_stride_with_dilation=[False, True, True]

    同时根据 OS 切换 ASPP 的 atrous rates：
    - OS=16： [6, 12, 18]
    - OS=8 ： [12, 24, 36]
    """
    if output_stride == 8:
        replace_stride_with_dilation = [False, True, True]
        aspp_dilate = [12, 24, 36]
    else:
        replace_stride_with_dilation = [False, False, True]
        aspp_dilate = [6, 12, 18]

    # 构建 backbone（resnet50/resnet101），并配置 dilation 替换策略
    backbone = resnet.__dict__[backbone_name](
        pretrained=pretrained_backbone,
        replace_stride_with_dilation=replace_stride_with_dilation,
    )

    # ResNet layer4 输出通道固定 2048；layer1 输出通道 256（Bottleneck expansion=4）
    inplanes = 2048
    low_level_planes = 256

    # DeepLabV3+：需要 out + low_level
    return_layers = {"layer4": "out", "layer1": "low_level"}
    classifier = DeepLabHeadV3Plus(inplanes, low_level_planes, num_classes, aspp_dilate, use_haam=use_haam)

    # 让 backbone 输出变成 dict：{'out': ..., 'low_level': ...}
    backbone = IntermediateLayerGetter(backbone, return_layers=return_layers)

    model = DeepLabV3Plus(backbone, classifier)
    return model


def _segm_xception(backbone_name, num_classes, output_stride, pretrained_backbone, use_haam=False):
    """
    构建基于 Xception 主干的 DeepLabV3+ 模型。

    支持三种字符串：
        - 'xception'   : 默认等价于使用完整 Middle flow 的 'xception16'
        - 'xception16' : Middle flow 使用 16 个 block（论文中较深的版本）
        - 'xception8'  : Middle flow 使用 8 个 block（相对轻量版）

    参数：
        backbone_name: 见上
        num_classes:   类别数（含背景）
        output_stride: 输出步长，8 或 16
        pretrained_backbone: 是否加载（ImageNet / VOC）预训练的 Xception 主干
    """

    # 1) ASPP 的空洞率设置，和 ResNet / MobileNet 版本保持一致
    if output_stride == 8:
        aspp_dilate = [12, 24, 36]
    else:  # output_stride == 16
        aspp_dilate = [6, 12, 18]

    # 2) 根据 backbone_name 选择具体的 Xception 变体
    #    - 'xception' / 'xception16' -> variant='xception16'
    #    - 'xception8'               -> variant='xception8'
    if backbone_name in ("xception", "xception16"):
        variant = "xception16"
    elif backbone_name == "xception8":
        variant = "xception8"
    else:
        raise ValueError(f"Unknown xception backbone_name: {backbone_name}")

    # 构建 Xception 主干（封装后 forward 返回 dict：{"out", "low_level"}）
    backbone = xception.XceptionBackbone(
        output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
        variant=variant,
    )

    # 根据 Xception 实现：
    #   - high-level 特征：通道数 2048
    #   - low-level 特征：通道数 256
    inplanes = 2048
    low_level_planes = 256

    # 3) DeepLabV3+ 的 head（ASPP + Decoder）
    classifier = DeepLabHeadV3Plus(
        in_channels=inplanes,
        low_level_channels=low_level_planes,
        num_classes=num_classes,
        aspp_dilate=aspp_dilate,
        use_haam=use_haam,
    )

    # 4) 封装成统一的 DeepLabV3Plus 模型外壳
    # 注意：这里不再用 IntermediateLayerGetter，
    # 因为 XceptionBackbone 自己已经返回 dict 了
    model = DeepLabV3Plus(backbone, classifier)
    return model


def _segm_mobilenet(backbone_name, num_classes, output_stride, pretrained_backbone, use_haam=False):
    """
    构建 MobileNetV2 backbone 的 DeepLabV3+。

    mobilenet_v2 内部支持 output_stride：
    - 到达目标 OS 后停止继续下采样（stride->1），改用 dilation 累积。
    """
    if output_stride == 8:
        aspp_dilate = [12, 24, 36]
    else:
        aspp_dilate = [6, 12, 18]

    backbone = mobilenetv2.mobilenet_v2(
        pretrained=pretrained_backbone,
        output_stride=output_stride,
    )

    # 关键技巧：把 features 切成 low/high 两段，供 V3+ decoder 使用
    # low_level_features: features[0:4]  （一般是 stride=4 左右的浅层细节）
    # high_level_features: features[4:-1]（更深层语义）
    backbone.low_level_features = backbone.features[0:4]
    backbone.high_level_features = backbone.features[4:-1]
    backbone.features = None
    backbone.classifier = None

    # mobilenetv2 的 high_level 最终输出通道 320，low_level 输出通道 24
    inplanes = 320
    low_level_planes = 24

    return_layers = {"high_level_features": "out", "low_level_features": "low_level"}
    classifier = DeepLabHeadV3Plus(inplanes, low_level_planes, num_classes, aspp_dilate, use_haam=use_haam)

    backbone = IntermediateLayerGetter(backbone, return_layers=return_layers)
    model = DeepLabV3Plus(backbone, classifier)
    return model


def _load_model(backbone, num_classes, output_stride, pretrained_backbone, use_haam=False):
    """
    统一入口：根据 backbone 字符串选择不同的 DeepLabV3+ 组装函数。
    已支持：
        - 'resnet50' / 'resnet101'
        - 'mobilenetv2'
        - 'xception'   / 'xception16'（完整 Middle flow）
        - 'xception8'  （轻量 Middle flow）
    """
    if backbone == "mobilenetv2":
        model = _segm_mobilenet(
            backbone, num_classes,
            output_stride=output_stride,
            pretrained_backbone=pretrained_backbone,
            use_haam=use_haam,
        )
    elif backbone.startswith("resnet"):
        model = _segm_resnet(
            backbone, num_classes,
            output_stride=output_stride,
            pretrained_backbone=pretrained_backbone,
            use_haam=use_haam,
        )
    elif backbone in ("xception", "xception16", "xception8"):
        model = _segm_xception(
            backbone, num_classes,
            output_stride=output_stride,
            pretrained_backbone=pretrained_backbone,
            use_haam=use_haam,
        )
    else:
        raise NotImplementedError(f"Backbone {backbone} is not supported.")
    return model


# --------------------------
# 只保留 Deeplab v3+ 工厂函数
# --------------------------
def deeplabv3plus_resnet50(num_classes=21, output_stride=8, pretrained_backbone=False, use_haam=False):
    return _load_model(
        "resnet50", num_classes,
        output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
        use_haam=use_haam,
    )


def deeplabv3plus_resnet101(num_classes=21, output_stride=8, pretrained_backbone=False, use_haam=False):
    return _load_model(
        "resnet101", num_classes,
        output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
        use_haam=use_haam,
    )


def deeplabv3plus_mobilenet(num_classes=21, output_stride=8, pretrained_backbone=False, use_haam=False):
    return _load_model(
        "mobilenetv2", num_classes,
        output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
        use_haam=use_haam,
    )


def deeplabv3plus_xception8(num_classes=21, output_stride=8, pretrained_backbone=False, use_haam=False):
    """
    Xception 轻量版（middle_blocks = 8）对应的 DeepLabV3+。
    """
    return _load_model(
        "xception8", num_classes,
        output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
        use_haam=use_haam,
    )


def deeplabv3plus_xception16(num_classes=21, output_stride=8, pretrained_backbone=False, use_haam=False):
    """
    Xception 完整版（middle_blocks = 16）对应的 DeepLabV3+。
    """
    return _load_model(
        "xception16", num_classes,
        output_stride=output_stride,
        pretrained_backbone=pretrained_backbone,
        use_haam=use_haam,
    )


def unet_mobilenet(num_classes=21, output_stride=16, pretrained_backbone=False, use_haam=False):
    """
    U-Net + MobileNetV2 encoder + HAAM (CemSNet 论文 U-Net 变体).

    和 deeplabv3plus_mobilenet 的区别:
      - 无 ASPP, 用 U-Net 对称 decoder + skip connection
      - HAAM 作用于 skip connection (vs ASPP 输出)

    output_stride 参数仅为接口兼容被接受, U-Net 用 MobileNetV2 标准 stride (s32), 不使用.
    """
    return UnetMobileNet(
        num_classes=num_classes,
        use_haam=use_haam,
        pretrained_backbone=pretrained_backbone,
    )


def unet_resnet50(num_classes=21, output_stride=16, pretrained_backbone=False, use_haam=False,
                  attn=None):
    """
    U-Net + ResNet50 encoder + 可选跳跃连接注意力 (CemSNet 论文 U-Net 变体, ResNet 版本).

    和 deeplabv3plus_resnet50 的区别:
      - 无 ASPP, 用 U-Net 对称 decoder + skip connection
      - 注意力作用于 skip connection (vs ASPP 输出)
      - HAAM 用 reduced_channels 压缩 (ResNet skip 最宽 1024ch, 不压缩会参数爆炸)

    attn: "none"/"haam"/"se"/"cbam"/"ag". 为 None 时退回 use_haam 的布尔语义.
          SE/CBAM/AG 作为 HAAM 的对照, 挂载位置完全相同.
          "ag" = Attention U-Net (Oktay et al., 2018) 的注意力门.

    output_stride 参数仅为接口兼容被接受, U-Net 用 ResNet 标准 stride (s32), 不使用.
    """
    return UnetResNet(
        num_classes=num_classes,
        use_haam=use_haam,
        attn=attn,
        pretrained_backbone=pretrained_backbone,
    )


def unet_vgg(num_classes=21, output_stride=16, pretrained_backbone=False, use_haam=False):
    """
    Original U-Net (Ronneberger et al., 2015) - CemSNet 论文 [12] 对比基线.

    经典 VGG-style encoder + 对称 decoder + skip connection.
      - 无预训练 backbone (从零训练, 和论文 [12] 一致)
      - 无 HAAM (use_haam 被忽略)
      - 无 ASPP

    output_stride / pretrained_backbone / use_haam 仅接口兼容, 全部忽略.
    """
    return UnetVGG(num_classes=num_classes)


def owcsnet(num_classes=21, output_stride=16, pretrained_backbone=False, use_haam=True):
    """
    OWCSNet = Oil Well Cement Segmentation Net (本工作提出).

    架构: U-Net + ResNet50 encoder + HAAM (作用于 skip connection).
    等价于 unet_resnet50(use_haam=True), 但 use_haam 强制为 True (OWCSNet 定义上必带 HAAM).

    参数:
        num_classes: 类别数 (含背景)
        pretrained_backbone: 是否用 ImageNet 预训练 ResNet50
        use_haam: 接口兼容, 强制 True (忽略传入值)
        output_stride: 接口兼容, U-Net 不使用
    """
    return UnetResNet(
        num_classes=num_classes,
        use_haam=True,
        pretrained_backbone=pretrained_backbone,
    )


def swin_unet(num_classes=21, output_stride=16, pretrained_backbone=False, use_haam=False):
    """
    Swin-Unet (Cao et al., 2022) - 纯 Transformer U 形分割网络, 论文对比基线.

    encoder = Swin-Tiny (ImageNet 预训练), decoder = 对称 Swin blocks + patch expanding.

    output_stride / use_haam 仅接口兼容, 均忽略 (Swin 用固定 stride 4/8/16/32;
    HAAM 是本工作的模块, 不加到对比模型上).

    注意: 输入尺寸固定 512, 训练时 --crop_size 必须为 512.
    """
    return SwinUnet(
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
        img_size=512,
    )


def unetpp_resnet50(num_classes=21, output_stride=16, pretrained_backbone=False,
                    use_haam=False, deep_supervision=False):
    """
    UNet++ (Zhou et al., 2018/2019) + ResNet50 encoder - 表 5 对比基线.

    与 unet_resnet50 共用同一个 ResNetBackbone, 主干权重来源 (torchvision
    IMAGENET1K_V1)、特征层选取与输入归一化完全一致, 差异只在解码器:
    单条跳跃连接被替换为嵌套的稠密连接, 浅层特征在与深层拼接前先过若干卷积块
    逐级补语义. 这与本文"在跳跃连接上挂注意力做筛选"是针对同一问题的两种解法.

    deep_supervision 默认 False: 本文其余各行均无深监督, 开启会引入额外的
    损失项差异, 破坏可比性.

    output_stride / use_haam 仅接口兼容, 均忽略 (UNet++ 作为对照方法不挂 HAAM).
    """
    return UnetPlusPlusResNet(
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
        deep_supervision=deep_supervision,
    )


def transunet(num_classes=21, output_stride=16, pretrained_backbone=False, use_haam=False):
    """
    TransUNet (Chen et al., 2021), R50-ViT-B/16 混合编码器 + CUP 解码器 - 表 5 对比基线.

    与其余各行的两点协议差异, 需在正文脚注交代:
      1) 主干是 BiT 风格 ResNetV2-50 + ViT-B/16, 权重取 timm 的
         vit_base_r50_s16_384.orig_in21k_ft_in1k (21k 预训练 + 1k 微调,
         最终监督数据为 ImageNet-1k, 与其余各行的 IMAGENET1K_V1 同源);
         架构与原文一致, 但主干家族与其余各行 (torchvision ResNet50) 不同.
      2) 参数量约 9.8e7, 是 U-Net+ResNet50 的两倍以上.

    output_stride / use_haam 仅接口兼容, 均忽略.
    注意: 输入边长需为 16 的倍数 (本文固定 512).
    """
    return TransUNet(
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
    )


def fcn_resnet50(num_classes=2, output_stride=16, pretrained_backbone=False, use_haam=False):
    """FCN (Long et al., 2015) + ResNet50, SOTA 对比基线.

    torchvision FCN 返回 OrderedDict{"out": tensor}, 包装成纯 tensor 供训练脚本
    使用 ([N, C, H, W]); 全分辨率输出 512x512. 从零训练, 与 U-Net(VGG) 经典基线一致.
    output_stride / use_haam 仅接口兼容, 均忽略.
    """
    import torch.nn as nn
    from torchvision.models.segmentation import fcn_resnet50 as _fcn
    m = _fcn(num_classes=num_classes, pretrained=False)

    class Wrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.backbone = m.backbone          # 供 build_optimizer 分组
            self.classifier = m.classifier

        def forward(self, x):
            return self.m(x)["out"]

    return Wrapper(m)


