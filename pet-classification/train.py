import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from typing import Dict, Optional, Tuple
from data_loader import get_dataloaders
from models import build_model
import sys
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# 训练 & 验证
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc='训练中', leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return running_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc='评估中', leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return running_loss / total, 100. * correct / total


# 优化器：差异化学习率
def get_optimizer(model, base_lr, ft_lr_factor, optimizer_type='sgd', weight_decay=1e-4):
    """为分类器（新增层）使用 base_lr，其余层使用 base_lr * ft_lr_factor"""
    classifier_name = getattr(model, 'classifier_name', 'fc')   # 从 models.py 继承的属性
    classifier_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if classifier_name in name:
            classifier_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {'params': classifier_params, 'lr': base_lr},
        {'params': other_params, 'lr': base_lr * ft_lr_factor}
    ]

    if optimizer_type.lower() == 'sgd':
        optimizer = optim.SGD(param_groups, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'adam':
        optimizer = optim.Adam(param_groups, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'adamw':
        optimizer = optim.AdamW(param_groups, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    return optimizer


# 完整训练流程 
def run_training(
    model,
    train_loader,
    val_loader,
    epochs: int,
    base_lr: float,
    ft_lr_factor: float,
    device: str = 'cuda',
    optimizer_type: str = 'sgd',
    scheduler_type: Optional[str] = 'cosine',
    weight_decay: float = 1e-4,
    output_dir: str = 'outputs',
    arch_name: str = 'model',
    save_best: bool = True,
    early_stop_patience: Optional[int] = None,
) -> Dict[str, list]:
    """
    返回包含 train_loss, train_acc, val_loss, val_acc 的历史字典，
    并保存 best_acc, best_epoch 以及最佳模型权重。
    """
    os.makedirs(output_dir, exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, base_lr, ft_lr_factor, optimizer_type, weight_decay)

    # 学习率调度器
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    elif scheduler_type is None:
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")

    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    best_acc = 0.0
    best_epoch = 0
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch:03d}/{epochs} | 训练损失: {train_loss:.4f} 准确率: {train_acc:.2f}% | "
              f"验证损失: {val_loss:.4f} 准确率: {val_acc:.2f}%")

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            if save_best:
                torch.save(model.state_dict(), os.path.join(output_dir, f'{arch_name}_best.pth'))
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        # 早停检查
        if early_stop_patience and no_improve_epochs >= early_stop_patience:
            print(f"早停触发于 epoch {epoch}")
            break

    # 记录最终结果并保存历史文件
    history['best_acc'] = best_acc
    history['best_epoch'] = best_epoch
    with open(os.path.join(output_dir, f'{arch_name}_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"训练完成，最佳验证准确率: {best_acc:.2f}%（epoch {best_epoch}）")
    return history


# 独立测试入口
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='快速训练测试入口')
    parser.add_argument('--root', type=str, default='.', help='数据集根目录，默认为当前目录')
    parser.add_argument('--arch', type=str, default='resnet18',
                        choices=['resnet18', 'resnet34', 'se_resnet18', 'cbam_resnet18', 'vit_tiny', 'swin_t'])
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='是否使用预训练权重 (默认 True)')
    parser.add_argument('--epochs', type=int, default=5, help='训练总 epoch 数')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.01, help='分类器学习率')
    parser.add_argument('--ft_lr_factor', type=float, default=0.1, help='骨干网络学习率倍数')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default='outputs', help='保存模型和记录的文件夹')
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step', 'none'])
    args = parser.parse_args()

    # 加载数据
    train_loader, test_loader = get_dataloaders(args.root, args.batch_size, num_workers=0)

    # 构建模型
    model = build_model(args.arch, num_classes=37, pretrained=args.pretrained)
    model = model.to(args.device)
    print(f"模型 '{args.arch}' 已构建，使用设备: {args.device}")

    # 训练
    scheduler_type = None if args.scheduler == 'none' else args.scheduler
    history = run_training(
        model, train_loader, test_loader,
        epochs=args.epochs,
        base_lr=args.lr,
        ft_lr_factor=args.ft_lr_factor,
        device=args.device,
        optimizer_type='sgd',
        scheduler_type=scheduler_type,
        output_dir=args.output_dir,
        arch_name=args.arch,
        save_best=True
    )