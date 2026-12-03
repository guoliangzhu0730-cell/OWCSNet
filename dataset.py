import os
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import Config

class CementSEMDataset(Dataset):
    """
    油井水泥SEM图像数据集
    支持: FA30, FA15ESP15, ESP30 三种配比
         25°C, 50°C, 80°C 三种养护温度
    """
    def __init__(self, config, mode='train', labeled=True, transform=None,
                 specific_mixture=None, specific_temperature=None):
        self.config = config
        self.mode = mode
        self.labeled = labeled
        self.transform = transform
        self.image_paths = []
        self.mask_paths = []

        # 筛选实验组
        mixtures = [specific_mixture] if specific_mixture else config.MIXTURES
        temperatures = [specific_temperature] if specific_temperature else config.TEMPERATURES

        # 收集所有图像路径
        for mixture in mixtures:
            for temp in temperatures:
                img_dir = self._get_image_dir(mixture, temp)
                if os.path.exists(img_dir):
                    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.tif')])
                    for img_file in img_files:
                        img_path = os.path.join(img_dir, img_file)
                        mask_path = self._get_mask_path(img_file, mixture, temp)

                        if labeled:
                            if os.path.exists(mask_path):
                                self.image_paths.append(img_path)
                                self.mask_paths.append(mask_path)
                        else:
                            # 无标注数据用于半监督
                            if not os.path.exists(mask_path):
                                self.image_paths.append(img_path)

        print(f"{mode} {'labeled' if labeled else 'unlabeled'}: {len(self.image_paths)} images")

    def _get_image_dir(self, mixture, temperature):
        """根据配比和温度获取图像目录"""
        if temperature == 25:
            return os.path.join(self.config.DATA_ROOT, 'SEM-2.11', 'zgl', '25-7d')
        elif temperature == 50:
            return os.path.join(self.config.DATA_ROOT, 'SEM-2.11', 'zgl', '50-7d')
        elif temperature == 80:
            return os.path.join(self.config.DATA_ROOT, 'SEM-3-8', '7D-80')
        return None

    def _get_mask_path(self, img_file, mixture, temperature):
        """获取标注mask路径"""
        mask_name = img_file.replace('.tif', '_mask.png')
        return os.path.join(self.config.ANNOTATION_DIR, f"{mixture}_{temperature}°C", mask_name)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 读取SEM灰度图
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.config.IMAGE_SIZE)

        if self.labeled:
            # 读取标注
            mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, self.config.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)  # 二值化

            if self.transform:
                augmented = self.transform(image=img, mask=mask)
                img, mask = augmented['image'], augmented['mask']
            else:
                img = transforms.ToTensor()(img)
                mask = torch.from_numpy(mask).float()

            return img, mask
        else:
            # 无标注数据: 返回弱增强和强增强版本
            img_weak = self._weak_augment(img)
            img_strong = self._strong_augment(img)
            return img_weak, img_strong, self.image_paths[idx]

    def _weak_augment(self, img):
        """弱增强: 翻转 + 亮度微调"""
        aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.Normalize(mean=0.5, std=0.5),
            ToTensorV2(),
        ])
        return aug(image=img)['image']

    def _strong_augment(self, img):
        """强增强: 颜色抖动 + 模糊 + 噪声"""
        aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, p=0.8),
            A.GaussianBlur(blur_limit=(3, 7), p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
            A.Normalize(mean=0.5, std=0.5),
            ToTensorV2(),
        ])
        return aug(image=img)['image']


def get_train_transforms():
    """有监督训练的增强"""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussianBlur(blur_limit=3, p=0.3),
        A.Normalize(mean=0.5, std=0.5),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.Normalize(mean=0.5, std=0.5),
        ToTensorV2(),
    ])


def get_data_loaders(config):
    """获取所有数据加载器"""
    train_labeled_dataset = CementSEMDataset(
        config, mode='train', labeled=True, transform=get_train_transforms()
    )
    train_unlabeled_dataset = CementSEMDataset(
        config, mode='train', labeled=False
    )
    val_dataset = CementSEMDataset(
        config, mode='val', labeled=True, transform=get_val_transforms()
    )

    labeled_loader = DataLoader(
        train_labeled_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=4, pin_memory=True
    )
    unlabeled_loader = DataLoader(
        train_unlabeled_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=4, pin_memory=True
    )

    return labeled_loader, unlabeled_loader, val_loader


def get_group_specific_loader(config, mixture, temperature, transform=None):
    """获取特定实验组的数据加载器(用于最终分析)"""
    dataset = CementSEMDataset(
        config, mode='test', labeled=False,
        specific_mixture=mixture, specific_temperature=temperature
    )
    return DataLoader(dataset, batch_size=1, shuffle=False)
