# 配置文件 - 碱激发粉煤灰/蛋壳粉油井水泥微观结构分割
import torch

class Config:
    # 数据配置
    IMAGE_SIZE = (512, 512)
    INPUT_CHANNELS = 1  # SEM灰度图
    NUM_CLASSES = 2     # 背景(0) vs 孔隙(1)

    # 实验分组: 配比 × 温度
    MIXTURES = ['FA30', 'FA15ESP15', 'ESP30']  # 三种配比
    TEMPERATURES = [25, 50, 80]                 # 三种养护温度
    CURING_TIME = '7d'                           # 养护时间

    # 模型配置
    BACKBONE = 'mobilenetv2'
    ASPP_DILATIONS = [6, 12, 18]
    USE_HAAM = True

    # 训练配置
    BATCH_SIZE = 8
    EPOCHS = 500
    INIT_LR = 7e-3
    MIN_LR = 1e-4
    WEIGHT_DECAY = 1e-4
    MOMENTUM = 0.9

    # 两阶段训练
    FREEZE_EPOCHS = 200
    UNFREEZE_EPOCHS = 300

    # 半监督学习
    SEMI_SUPERVISION = True
    LABELED_RATIO = 0.4  # 标注数据比例
    PSEUDO_LABEL_THRESHOLD = 0.95
    UNSUP_LOSS_WEIGHT = 1.0

    # 数据增强
    AUGMENTATION_STRONG = True
    CUTMIX_PROB = 0.5

    # 损失函数
    USE_DICE_LOSS = True
    USE_FOCAL_LOSS = False

    # 路径配置
    DATA_ROOT = r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\raw_images'
    ANNOTATION_DIR = r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\annotations'
    MODEL_SAVE_DIR = r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\models'
    RESULT_DIR = r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\results'

    # 设备
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 随机种子
    SEED = 42

    # 物理参数 (用于渗透率计算)
    KOZENY_CONSTANT = 5.0  # Blake-Kozeny方程常数
    PARTICLE_DIAMETER = 10.0  # 等效颗粒直径 (μm)

    @classmethod
    def get_group_name(cls, mixture, temperature):
        """获取实验组名称: FA30_25°C_7d"""
        return f"{mixture}_{temperature}°C_{cls.CURING_TIME}"
