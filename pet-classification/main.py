import os
import json
import argparse
import torch
from data_loader import get_dataloaders
from models import build_model
from train import run_training
from utils import plot_training_curves, plot_comparison, plot_bar_comparison, load_experiment_history
import sys
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def single_experiment(args):
    """根据命令行参数运行单个训练实验"""
    # 数据集
    train_loader, test_loader = get_dataloaders(args.root, args.batch_size, num_workers=args.num_workers)

    # 模型
    model = build_model(args.arch, num_classes=37, pretrained=args.pretrained)
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    model = model.to(device)
    print(f"Model: {args.arch} | Pretrained: {args.pretrained} | Device: {device}")

    # 训练
    history = run_training(
        model,
        train_loader,
        test_loader,
        epochs=args.epochs,
        base_lr=args.lr,
        ft_lr_factor=args.ft_lr_factor,
        device=device,
        optimizer_type=args.optimizer,
        scheduler_type=args.scheduler,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
        arch_name=args.arch,
        save_best=True,
        early_stop_patience=args.early_stop
    )

    # 绘制并保存曲线
    curve_path = os.path.join(args.output_dir, f'{args.arch}_training_curves.png')
    plot_training_curves(history, curve_path)

    return history


def run_all_experiments(args):
    """
    自动运行所有要求完成的实验：
    1. Baseline (ResNet18 预训练微调)
    2. 预训练消融实验（随机初始化）
    3. 注意力机制：SE-ResNet18, CBAM-ResNet18, ViT-Tiny
    4. 超参数分析：不同学习率和训练轮数
    """
    base_output = args.output_dir
    os.makedirs(base_output, exist_ok=True)

    # 固定参数
    batch_size = args.batch_size
    num_workers = args.num_workers
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    epochs_default = args.epochs  # 默认30
    lr_default = args.lr         # 默认0.01
    ft_factor = 0.1

    experiments_history = {}

    # 1. Baseline: ResNet18 预训练微调
    print("\n[1/5] Baseline: ResNet18 预训练微调")
    arch = 'resnet18'
    out_dir = os.path.join(base_output, 'baseline')
    train_loader, test_loader = get_dataloaders(args.root, batch_size, num_workers)
    model = build_model(arch, num_classes=37, pretrained=True).to(device)
    history = run_training(
        model, train_loader, test_loader,
        epochs=epochs_default, base_lr=lr_default, ft_lr_factor=ft_factor,
        device=device, optimizer_type='sgd', scheduler_type='cosine',
        output_dir=out_dir, arch_name=arch, save_best=True
    )
    plot_training_curves(history, os.path.join(out_dir, f'{arch}_curves.png'))
    experiments_history['ResNet18 (Pretrained)'] = history

    # 2. 消融实验：随机初始化
    print("\n[2/5] 消融实验: ResNet18 随机初始化")
    out_dir = os.path.join(base_output, 'ablation_scratch')
    model = build_model(arch, num_classes=37, pretrained=False).to(device)
    history = run_training(
        model, train_loader, test_loader,
        epochs=epochs_default, base_lr=lr_default, ft_lr_factor=1.0,  # 所有层相同学习率
        device=device, optimizer_type='sgd', scheduler_type='cosine',
        output_dir=out_dir, arch_name='resnet18_scratch', save_best=True
    )
    plot_training_curves(history, os.path.join(out_dir, 'resnet18_scratch_curves.png'))
    experiments_history['ResNet18 (Scratch)'] = history

    # 3. 注意力机制对比
    attention_archs = ['se_resnet18', 'cbam_resnet18']
    if torch.cuda.is_available():
        attention_archs.append('vit_tiny')
    else:
        print("警告：CUDA 不可用，跳过 ViT-Tiny 以节省时间")

    for att_arch in attention_archs:
        print(f"\n[3/5] 注意力机制: {att_arch}")
        out_dir = os.path.join(base_output, f'attn_{att_arch}')
        try:
            model = build_model(att_arch, num_classes=37, pretrained=True).to(device)
            history = run_training(
                model, train_loader, test_loader,
                epochs=epochs_default, base_lr=lr_default, ft_lr_factor=ft_factor,
                device=device, optimizer_type='sgd', scheduler_type='cosine',
                output_dir=out_dir, arch_name=att_arch, save_best=True
            )
            plot_training_curves(history, os.path.join(out_dir, f'{att_arch}_curves.png'))
            experiments_history[att_arch] = history
        except Exception as e:
            print(f"运行 {att_arch} 失败: {e}")

    # 4. 超参数分析：学习率
    print("\n[4/5] 超参数分析: 学习率")
    lr_candidates = [0.001, 0.005, 0.01, 0.02]
    for lr in lr_candidates:
        out_dir = os.path.join(base_output, f'hp_lr_{lr}')
        model = build_model('resnet18', num_classes=37, pretrained=True).to(device)
        history = run_training(
            model, train_loader, test_loader,
            epochs=min(epochs_default, 20),  # 减小 epoch 加速超参数搜索
            base_lr=lr, ft_lr_factor=ft_factor,
            device=device, optimizer_type='sgd', scheduler_type='cosine',
            output_dir=out_dir, arch_name=f'lr_{lr}', save_best=True
        )
        experiments_history[f'lr={lr}'] = history

    # 5. 超参数分析：训练轮数
    print("\n[5/5] 超参数分析: 训练轮数")
    epoch_candidates = [15, 30, 50]
    for ep in epoch_candidates:
        out_dir = os.path.join(base_output, f'hp_epochs_{ep}')
        model = build_model('resnet18', num_classes=37, pretrained=True).to(device)
        history = run_training(
            model, train_loader, test_loader,
            epochs=ep, base_lr=lr_default, ft_lr_factor=ft_factor,
            device=device, optimizer_type='sgd', scheduler_type='cosine',
            output_dir=out_dir, arch_name=f'ep_{ep}', save_best=True
        )
        experiments_history[f'epochs={ep}'] = history

    # 生成对比图表
    print("\n生成对比图表")
    # 主要模型对比（基线、消融、注意力）
    main_models = {
        k: v for k, v in experiments_history.items()
        if k in ['ResNet18 (Pretrained)', 'ResNet18 (Scratch)', 'se_resnet18', 'cbam_resnet18', 'vit_tiny']
    }
    if main_models:
        plot_comparison(
            main_models, metric='val_acc',
            save_path=os.path.join(base_output, 'main_model_comparison.png'),
            title='Model Comparison (Val Accuracy)'
        )
        best_accs = {name: max(hist['val_acc']) for name, hist in main_models.items()}
        plot_bar_comparison(best_accs, os.path.join(base_output, 'main_model_bar.png'))

    # 超参数学习率对比
    lr_models = {k: v for k, v in experiments_history.items() if k.startswith('lr=')}
    if lr_models:
        plot_comparison(
            lr_models, metric='val_acc',
            save_path=os.path.join(base_output, 'lr_comparison.png'),
            title='学习率对比（验证准确率）'
        )
        best_lr = {name: max(hist['val_acc']) for name, hist in lr_models.items()}
        plot_bar_comparison(best_lr, os.path.join(base_output, 'lr_bar.png'), 'Best Accuracy (%)')

    # 超参数 epoch 对比
    ep_models = {k: v for k, v in experiments_history.items() if k.startswith('epochs=')}
    if ep_models:
        plot_comparison(
            ep_models, metric='val_acc',
            save_path=os.path.join(base_output, 'epoch_comparison.png'),
            title='Training Epochs Comparison (Val Accuracy)'
        )
        best_ep = {name: max(hist['val_acc']) for name, hist in ep_models.items()}
        plot_bar_comparison(best_ep, os.path.join(base_output, 'epoch_bar.png'), 'Best Accuracy (%)')

    print(f"\n全部实验完成，结果保存至 {base_output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Oxford Pet 品种分类项目')
    # 数据集与基本设置
    parser.add_argument('--root', type=str, default='.', help='数据集根目录')
    parser.add_argument('--output_dir', type=str, default='outputs', help='输出目录')

    # 模型与训练参数
    parser.add_argument('--arch', type=str, default='resnet18',
                        choices=['resnet18', 'resnet34', 'se_resnet18', 'cbam_resnet18', 'vit_tiny', 'swin_t'])
    parser.add_argument('--pretrained', action='store_true', default=True, help='使用预训练权重')
    parser.add_argument('--no_pretrained', dest='pretrained', action='store_false', help='随机初始化')
    parser.add_argument('--epochs', type=int, default=30, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.01, help='分类器学习率')
    parser.add_argument('--ft_lr_factor', type=float, default=0.1, help='骨干网络学习率倍数')
    parser.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'adam', 'adamw'])
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step', 'none'])
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--early_stop', type=int, default=None, help='早停耐心值')

    # 实验模式
    parser.add_argument('--run_all', action='store_true', help='自动运行所有对比实验（忽略其他模型参数）')

    args = parser.parse_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.run_all:
        run_all_experiments(args)
    else:
        # 单次实验
        single_experiment(args)