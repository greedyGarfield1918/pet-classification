import os
import json
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from typing import Dict, List, Tuple, Optional


def plot_training_curves(history: Dict[str, list], save_path: str):
    """绘制单个实验的训练曲线（loss 和 accuracy）并保存"""
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='训练损失')
    plt.plot(epochs, history['val_loss'], label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.title('损失曲线')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='训练准确率')
    plt.plot(epochs, history['val_acc'], label='验证准确率')
    plt.xlabel('Epoch')
    plt.ylabel('准确率 (%)')
    plt.title('准确率曲线')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"训练曲线已保存至 {save_path}")


def plot_comparison(
    experiments: Dict[str, Dict[str, list]],
    metric: str = 'val_acc',
    save_path: str = 'comparison.png',
    title: str = 'Model Comparison',
    ylabel: str = 'Validation Accuracy (%)'
):
    """
    绘制多个实验的对比曲线
    experiments: { experiment_name: history_dict }
    """
    plt.figure(figsize=(10, 6))
    for name, history in experiments.items():
        if metric in history:
            epochs = range(1, len(history[metric]) + 1)
            plt.plot(epochs, history[metric], label=name)

    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"对比图已保存至 {save_path}")


def load_experiment_history(json_path: str) -> Dict:
    """从 JSON 文件加载历史记录"""
    with open(json_path, 'r') as f:
        return json.load(f)


def generate_summary_table(experiments: Dict[str, Dict]) -> List[Tuple[str, float, float]]:
    """
    生成实验总结表格（名称、最佳准确率、最终准确率）
    """
    summary = []
    for name, hist in experiments.items():
        best = max(hist['val_acc']) if 'val_acc' in hist else hist.get('best_acc', 0)
        final = hist['val_acc'][-1] if hist.get('val_acc') else 0
        summary.append((name, best, final))
    return summary


def plot_bar_comparison(experiments: Dict[str, float], save_path: str, ylabel: str = 'Best Accuracy (%)'):
    """绘制柱状图对比不同实验的最佳值"""
    names = list(experiments.keys())
    values = list(experiments.values())
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, values, color='skyblue')
    plt.ylabel(ylabel)
    plt.title('Best Validation Accuracy Comparison')
    plt.xticks(rotation=45, ha='right')
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{v:.2f}',
                 ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"柱状图已保存至 {save_path}")