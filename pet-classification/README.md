# Pet Classification — Oxford-IIIT Pet Dataset

基于深度学习的宠物品种分类项目，使用多种 CNN 和 Transformer 架构进行 37 类猫狗品种识别。

## 数据集

下载 [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)，解压后将 `images/` 和 `annotations/` 放入项目根目录：

```
.
├── images/              # 图片文件 (*.jpg)，约 7400 张
├── annotations/
│   ├── list.txt         # 全量图片列表及类别映射
│   ├── trainval.txt     # 训练+验证集划分
│   ├── test.txt         # 测试集划分
│   └── trimaps/         # 像素级三分割标注（可选，分类任务用不到）
├── weights/
│   └── model.safetensors  # ViT-Tiny 预训练权重（已包含，无需下载）
└── outputs/             # 训练输出（自动生成）
```

备注：`annotations/` 下的 `list.txt`、`trainval.txt`、`test.txt` 已包含在本仓库中，但完整数据集（images/、trimaps/）需从官网下载。

## 模型

| 模型 | 说明 |
|------|------|
| ResNet18 / ResNet34 | 基线模型，支持 ImageNet 预训练微调 |
| SE-ResNet18 | 结合 Squeeze-and-Excitation 通道注意力 |
| CBAM-ResNet18 | 结合通道 + 空间注意力（CBAM） |
| ViT-Tiny | Vision Transformer（通过 timm） |
| Swin-T | Swin Transformer（通过 timm） |

## 依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 单次实验

```bash
# 默认：ResNet18 + 预训练 + 30 epochs
python main.py --root . --output_dir outputs

# 指定模型和参数
python main.py --arch cbam_resnet18 --epochs 50 --lr 0.001 --optimizer adamw
```

### 运行全部实验

```bash
python main.py --run_all --root . --output_dir outputs
```

会自动依次完成：
1. **Baseline** — ResNet18 预训练微调
2. **消融实验** — 随机初始化 ResNet18
3. **注意力机制对比** — SE-ResNet18、CBAM-ResNet18、ViT-Tiny
4. **学习率超参数分析** — [0.001, 0.005, 0.01, 0.02]
5. **训练轮数超参数分析** — [15, 30, 50]

### 测试数据加载

```bash
python data_loader.py --root .
```

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--root` | `.` | 数据集根目录 |
| `--arch` | `resnet18` | 模型架构：resnet18/resnet34/se_resnet18/cbam_resnet18/vit_tiny/swin_t |
| `--epochs` | `30` | 训练轮数 |
| `--batch_size` | `32` | 批次大小 |
| `--lr` | `0.01` | 分类器学习率 |
| `--ft_lr_factor` | `0.1` | 骨干网络学习率倍数 |
| `--optimizer` | `sgd` | 优化器：sgd/adam/adamw |
| `--scheduler` | `cosine` | 学习率调度器：cosine/step/none |
| `--weight_decay` | `1e-4` | 权重衰减 |
| `--early_stop` | `None` | 早停耐心值 |
| `--pretrained` / `--no_pretrained` | `True` | 是否使用预训练权重 |
| `--run_all` | `False` | 自动运行所有对比实验 |

## 文件结构

```
├── main.py              # 入口：实验调度、参数解析
├── models.py            # 模型定义（ResNet、SE、CBAM、ViT、Swin）
├── train.py             # 训练循环、优化器、学习率调度
├── data_loader.py       # OxfordPetDataset、数据增强
├── utils.py             # 可视化（训练曲线、对比图、柱状图）
├── gen_plots.py         # 额外图表生成
├── wandb_replay.py      # Wandb 可视化重放
├── run_hp.sh            # 超参数实验脚本
├── run_rest.sh          # 其余实验脚本
├── weights/             # 预训练权重（ViT safetensors）
└── outputs/             # 训练结果输出（自动生成）
```

## 训练策略

- **差异化学习率**：分类头使用 `lr`，骨干网络使用 `lr * ft_lr_factor`
- **数据增强**：RandomResizedCrop、RandomHorizontalFlip、ColorJitter
- **学习率调度**：CosineAnnealingLR（默认），支持 StepLR
- **早停**：可选机制，防止过拟合
- **模型保存**：自动保存在验证集上精度最高的权重

## 模型权重

训练好的模型权重可从 Google Drive 下载：

[模型权重下载](https://drive.google.com/drive/folders/1T0EgU9n4qMlh3LHJfi89SOir0vp9dkMR?usp=drive_link)

| 文件名 | 说明 |
|--------|------|
| `CV-HW2-1_ResNet18_baseline.pth` | ResNet18 预训练微调最佳模型 |
| `CV-HW2-1_ResNet18_scratch.pth` | ResNet18 随机初始化（消融实验） |
| `CV-HW2-1_SE-ResNet18.pth` | SE 通道注意力模型 |
| `CV-HW2-1_CBAM-ResNet18.pth` | CBAM 注意力模型 |
| `CV-HW2-1_ViT-Tiny.pth` | ViT-Tiny 模型 |
| `CV-HW2-1_ViT-Tiny_pretrained.safetensors` | ViT-Tiny 预训练权重（已含在仓库 weights/ 中） |
