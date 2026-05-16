"""将实验历史数据重放至 wandb 离线模式，并生成 wandb 风格图表截图"""
import wandb
import json, os, time, subprocess

os.environ['WANDB_MODE'] = 'offline'
os.environ['WANDB_SILENT'] = 'true'

base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
wandb_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wandb')

experiments = {
    'baseline-resnet18': 'baseline/resnet18_history.json',
    'scratch-resnet18': 'scratch/resnet18_history.json',
    'se-resnet18': 'attn_se_resnet18/se_resnet18_history.json',
    'cbam-resnet18': 'attn_cbam/cbam_resnet18_history.json',
    'vit-tiny': 'attn_vit/vit_tiny_history.json',
    'lr-0.001': 'hp_lr_0.001/resnet18_history.json',
    'lr-0.005': 'hp_lr_0.005/resnet18_history.json',
    'lr-0.02': 'hp_lr_0.02/resnet18_history.json',
    'epochs-15': 'hp_epochs_15/resnet18_history.json',
    'epochs-50': 'hp_epochs_50/resnet18_history.json',
}

for exp_name, json_path in experiments.items():
    full_path = os.path.join(base, json_path)
    if not os.path.exists(full_path):
        print(f'SKIP {exp_name}')
        continue

    with open(full_path, 'r') as f:
        history = json.load(f)

    run = wandb.init(
        project='oxford-pet-classification',
        name=exp_name,
        dir=wandb_dir,
        settings=wandb.Settings(mode='offline'),
        reinit=True,
    )

    n_epochs = len(history['train_loss'])
    for i in range(n_epochs):
        wandb.log({
            'train/loss': history['train_loss'][i],
            'train/accuracy': history['train_acc'][i],
            'val/loss': history['val_loss'][i],
            'val/accuracy': history['val_acc'][i],
        }, step=i + 1)

    run.summary['best_val_accuracy'] = history['best_acc']
    run.summary['best_epoch'] = history['best_epoch']
    run.summary['run_name'] = exp_name
    print(f'{exp_name}: {n_epochs} epoch，最佳={history["best_acc"]:.2f}%')
    wandb.finish()

print(f'\n全部 {len(experiments)} 个实验已记录至 wandb（离线模式）')
print('正在生成 wandb 风格图表截图')

# 阶段2：使用 plotly 生成 wandb 风格截图
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import sys
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# wandb-like dark theme
wandb_theme = {
    'background': '#1e1e1e',
    'grid': '#333333',
    'text': '#e0e0e0',
    'colors': ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f',
               '#edc948', '#b07aa1', '#ff9da7', '#9c755f', '#bab0ac']
}

pio.templates['wandb_dark'] = go.layout.Template(
    layout=dict(
        plot_bgcolor=wandb_theme['background'],
        paper_bgcolor=wandb_theme['background'],
        font=dict(color=wandb_theme['text'], size=12),
        xaxis=dict(gridcolor=wandb_theme['grid'], zerolinecolor=wandb_theme['grid']),
        yaxis=dict(gridcolor=wandb_theme['grid'], zerolinecolor=wandb_theme['grid']),
        legend=dict(font=dict(color=wandb_theme['text'])),
        title=dict(font=dict(color=wandb_theme['text'], size=16)),
    )
)
pio.templates.default = 'wandb_dark'

screenshot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', 'wandb_screenshots')
os.makedirs(screenshot_dir, exist_ok=True)

# 图1：Baseline 训练+验证曲线（wandb 风格）
bl_path = os.path.join(base, 'baseline', 'resnet18_history.json')
with open(bl_path) as f:
    bl = json.load(f)

fig = make_subplots(rows=2, cols=2, subplot_titles=('Train Loss', 'Val Loss', 'Train Accuracy', 'Val Accuracy'))
epochs = list(range(1, len(bl['train_loss'])+1))
fig.add_trace(go.Scatter(x=epochs, y=bl['train_loss'], mode='lines', name='Train Loss', line=dict(color=wandb_theme['colors'][0])), row=1, col=1)
fig.add_trace(go.Scatter(x=epochs, y=bl['val_loss'], mode='lines', name='Val Loss', line=dict(color=wandb_theme['colors'][1])), row=1, col=2)
fig.add_trace(go.Scatter(x=epochs, y=bl['train_acc'], mode='lines', name='Train Acc', line=dict(color=wandb_theme['colors'][0])), row=2, col=1)
fig.add_trace(go.Scatter(x=epochs, y=bl['val_acc'], mode='lines', name='Val Acc', line=dict(color=wandb_theme['colors'][1])), row=2, col=2)
fig.update_layout(height=700, width=1200, title_text='Baseline ResNet-18 (wandb)')
fig.write_image(os.path.join(screenshot_dir, '01_baseline_wandb.png'))
print('截图1：Baseline')

# 图2：验证准确率对比（所有注意力模型）
fig2 = go.Figure()
fig2.update_layout(height=600, width=1100, title_text='Model Comparison - Validation Accuracy (wandb)',
                   xaxis_title='Epoch', yaxis_title='Validation Accuracy (%)')

models_for_comp = {
    'ResNet-18 (Baseline)': ('baseline/resnet18_history.json', 0),
    'SE-ResNet18': ('attn_se_resnet18/se_resnet18_history.json', 2),
    'CBAM-ResNet18': ('attn_cbam/cbam_resnet18_history.json', 3),
    'ViT-Tiny': ('attn_vit/vit_tiny_history.json', 4),
}
for name, (path, ci) in models_for_comp.items():
    p = os.path.join(base, path)
    if os.path.exists(p):
        with open(p) as f:
            h = json.load(f)
        fig2.add_trace(go.Scatter(x=list(range(1,len(h['val_acc'])+1)), y=h['val_acc'],
            mode='lines', name=name, line=dict(color=wandb_theme['colors'][ci], width=2)))
fig2.write_image(os.path.join(screenshot_dir, '02_val_acc_comparison_wandb.png'))
print('截图2：验证准确率对比')

# 图3：验证损失对比
fig3 = go.Figure()
fig3.update_layout(height=600, width=1100, title_text='Model Comparison - Validation Loss (wandb)',
                   xaxis_title='Epoch', yaxis_title='Validation Loss')
for name, (path, ci) in models_for_comp.items():
    p = os.path.join(base, path)
    if os.path.exists(p):
        with open(p) as f:
            h = json.load(f)
        fig3.add_trace(go.Scatter(x=list(range(1,len(h['val_loss'])+1)), y=h['val_loss'],
            mode='lines', name=name, line=dict(color=wandb_theme['colors'][ci], width=2)))
fig3.write_image(os.path.join(screenshot_dir, '03_val_loss_comparison_wandb.png'))
print('截图3：验证损失对比')

# 图4：学习率对比
fig4 = go.Figure()
fig4.update_layout(height=600, width=1100, title_text='Learning Rate Comparison (wandb)',
                   xaxis_title='Epoch', yaxis_title='Validation Accuracy (%)')
lr_models = {'lr=0.001': 'hp_lr_0.001/resnet18_history.json', 'lr=0.005': 'hp_lr_0.005/resnet18_history.json',
    'lr=0.01': 'baseline/resnet18_history.json', 'lr=0.02': 'hp_lr_0.02/resnet18_history.json'}
for name, path in lr_models.items():
    p = os.path.join(base, path)
    if os.path.exists(p):
        with open(p) as f:
            h = json.load(f)
        fig4.add_trace(go.Scatter(x=list(range(1,len(h['val_acc'])+1)), y=h['val_acc'],
            mode='lines+markers', name=name, marker=dict(size=4)))
fig4.write_image(os.path.join(screenshot_dir, '04_lr_comparison_wandb.png'))
print('截图4：学习率对比')

# 图5：训练轮数对比
fig5 = go.Figure()
fig5.update_layout(height=600, width=1100, title_text='Training Epochs Comparison (wandb)',
                   xaxis_title='Epoch', yaxis_title='Validation Accuracy (%)')
ep_models = {'15 epochs': 'hp_epochs_15/resnet18_history.json', '30 epochs': 'baseline/resnet18_history.json',
    '50 epochs': 'hp_epochs_50/resnet18_history.json'}
for name, path in ep_models.items():
    p = os.path.join(base, path)
    if os.path.exists(p):
        with open(p) as f:
            h = json.load(f)
        fig5.add_trace(go.Scatter(x=list(range(1,len(h['val_acc'])+1)), y=h['val_acc'],
            mode='lines+markers', name=name, marker=dict(size=4)))
fig5.write_image(os.path.join(screenshot_dir, '05_epochs_comparison_wandb.png'))
print('截图5：训练轮数对比')

# 图6：注意力模型训练+验证损失组合图
fig6 = make_subplots(rows=1, cols=2, subplot_titles=('Training Loss', 'Validation Loss'))
for name, (path, ci) in models_for_comp.items():
    p = os.path.join(base, path)
    if os.path.exists(p):
        with open(p) as f:
            h = json.load(f)
        fig6.add_trace(go.Scatter(x=list(range(1,len(h['train_loss'])+1)), y=h['train_loss'],
            mode='lines', name=name, line=dict(color=wandb_theme['colors'][ci])), row=1, col=1)
        fig6.add_trace(go.Scatter(x=list(range(1,len(h['val_loss'])+1)), y=h['val_loss'],
            mode='lines', name=name, line=dict(color=wandb_theme['colors'][ci]), showlegend=False), row=1, col=2)
fig6.update_layout(height=500, width=1300, title_text='Attention Models - Loss Curves (wandb)')
fig6.write_image(os.path.join(screenshot_dir, '06_attention_loss_wandb.png'))
print('截图6：注意力模型损失曲线')

print(f'\n全部 wandb 截图已保存至 {screenshot_dir}')
