"""生成额外图表：验证损失对比与训练+验证损失曲线"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_experiment_history, plot_comparison
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')

# 1. 注意力模型验证损失对比
attn_models = {}
for name, path in [
    ('ResNet18', 'baseline/resnet18_history.json'),
    ('SE-ResNet18', 'attn_se_resnet18/se_resnet18_history.json'),
    ('CBAM-ResNet18', 'attn_cbam/cbam_resnet18_history.json'),
    ('ViT-Tiny', 'attn_vit/vit_tiny_history.json'),
]:
    full_path = os.path.join(base, path)
    if os.path.exists(full_path):
        attn_models[name] = load_experiment_history(full_path)

plot_comparison(attn_models, metric='val_loss',
    save_path=os.path.join(base, 'main_model_loss_comparison.png'),
    title='模型对比（验证损失）', ylabel='验证损失')

# 2. 注意力模型训练+验证损失对比
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, hist in attn_models.items():
    epochs = range(1, len(hist['train_loss']) + 1)
    axes[0].plot(epochs, hist['train_loss'], label=name)
    axes[1].plot(epochs, hist['val_loss'], label=name)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('损失')
axes[0].set_title('训练损失'); axes[0].legend(); axes[0].grid(True)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('损失')
axes[1].set_title('验证损失'); axes[1].legend(); axes[1].grid(True)
plt.tight_layout()
plt.savefig(os.path.join(base, 'attention_loss_curves.png'), dpi=150)
plt.close()
print('注意力模型损失曲线已保存')

# 3. 学习率验证损失对比
lr_models = {}
for lr, label in [('0.001','lr=0.001'),('0.005','lr=0.005'),('0.02','lr=0.02')]:
    path = os.path.join(base, f'hp_lr_{lr}', 'resnet18_history.json')
    if os.path.exists(path):
        lr_models[label] = load_experiment_history(path)
# Add baseline
bl_path = os.path.join(base, 'baseline', 'resnet18_history.json')
if os.path.exists(bl_path):
    lr_models['lr=0.01'] = load_experiment_history(bl_path)

# 注意：lr=0.01 基线为 30 epoch，其余为 20 epoch，保留基线作为参考
plot_comparison(lr_models, metric='val_loss',
    save_path=os.path.join(base, 'lr_loss_comparison.png'),
    title='学习率对比（验证损失）', ylabel='验证损失')

# 4. 训练轮数验证损失对比
ep_models = {}
for ep, label in [('15','epochs=15'),('50','epochs=50')]:
    path = os.path.join(base, f'hp_epochs_{ep}', 'resnet18_history.json')
    if os.path.exists(path):
        ep_models[label] = load_experiment_history(path)
if os.path.exists(bl_path):
    ep_models['epochs=30'] = load_experiment_history(bl_path)

plot_comparison(ep_models, metric='val_loss',
    save_path=os.path.join(base, 'epoch_loss_comparison.png'),
    title='训练轮数对比（验证损失）', ylabel='验证损失')

print('所有损失对比图已保存')
