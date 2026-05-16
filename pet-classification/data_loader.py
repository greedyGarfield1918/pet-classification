import os
import argparse
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
import sys
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

class OxfordPetDataset(Dataset):
    """Oxford-IIIT Pet Dataset 自定义加载器"""
    def __init__(self, root, split='trainval', transform=None):
        """
        root: 数据集根目录，其下应有 images/ 和 annotations/ 文件夹
        split: 'trainval' 或 'test'
        transform: 图像变换
        """
        self.root = root
        self.images_dir = os.path.join(root, 'images')
        self.transform = transform

        # 读取 trainval.txt 或 test.txt 中的图像 ID（不包含后缀）
        split_file = os.path.join(root, 'annotations', f'{split}.txt')
        with open(split_file, 'r') as f:
            self.samples = [line.strip().split()[0] for line in f.readlines() if line.strip()]

        # 构建 图像名（不含后缀） -> 类别 ID (0~36) 的映射，来自 list.txt
        list_file = os.path.join(root, 'annotations', 'list.txt')
        self.name_to_label = {}
        with open(list_file, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.strip().split()
                img_name = parts[0]
                class_id = int(parts[1]) - 1   # 转为 0~36
                self.name_to_label[img_name] = class_id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name = self.samples[idx] + '.jpg'   # 所有图片均为 .jpg 后缀
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        label = self.name_to_label[self.samples[idx]]

        if self.transform:
            image = self.transform(image)
        return image, label


def get_dataloaders(root, batch_size=32, num_workers=0):
    """返回 train 和 test 的 DataLoader"""
    # ImageNet 标准均值和标准差
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    train_dataset = OxfordPetDataset(root, split='trainval', transform=train_transform)
    test_dataset = OxfordPetDataset(root, split='test', transform=test_transform)

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=use_pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=use_pin_memory)
    return train_loader, test_loader


def imshow(img):
    """显示一个 Tensor 图像（反标准化）"""
    # img: (C, H, W)，标准化后需还原
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = img.numpy().transpose((1, 2, 0))
    img = std * img + mean   # 反标准化
    img = np.clip(img, 0, 1)
    plt.imshow(img)
    plt.axis('off')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='测试 Oxford-IIIT Pet Dataset 数据加载')
    parser.add_argument('--root', type=str, default='.',
                        help='数据集根目录 (包含 images/ 和 annotations/)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='测试时显示的一批样本数量')
    args = parser.parse_args()

    print(f"使用数据集根目录: {os.path.abspath(args.root)}")

    # 简单的测试变换（不进行复杂的增强，便于可视化）
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 加载 trainval 集
    try:
        dataset = OxfordPetDataset(root=args.root, split='trainval', transform=test_transform)
        print(f"训练+验证集样本数: {len(dataset)}")
    except Exception as e:
        print(f"加载 trainval 数据集失败: {e}")
        exit(1)

    # 加载 test 集
    try:
        test_dataset = OxfordPetDataset(root=args.root, split='test', transform=test_transform)
        print(f"测试集样本数: {len(test_dataset)}")
    except Exception as e:
        print(f"加载 test 数据集失败: {e}")
        exit(1)

    # 显示一批图像及其类别标签
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    data_iter = iter(loader)
    images, labels = next(data_iter)

    # 画出图像网格
    plt.figure(figsize=(12, 8))
    grid = make_grid(images, nrow=4)   # 每行4张
    # 反标准化并显示
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    grid = grid * std + mean
    grid = torch.clamp(grid, 0, 1)
    plt.imshow(grid.numpy().transpose((1, 2, 0)))
    # 构建标题：类别ID
    title = ' | '.join([f'ID:{l.item()}' for l in labels])
    plt.title(f'Labels: {title}')
    plt.axis('off')
    plt.show()

    # 也可打印类别映射验证
    print("类别ID范围:", min(labels).item(), "-", max(labels).item())
    print("数据加载测试成功！")