import os
import math
import torch
import torch.nn as nn
from torchvision.models.resnet import ResNet, BasicBlock, Bottleneck
from torchvision.models._api import WeightsEnum
from torchvision.models._utils import _ovewrite_named_param
from typing import Type, Any, Callable, Union, List, Optional
from safetensors.torch import load_file

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("警告：timm 未安装，ViT 和 Swin 不可用")

# 注意力模块
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.mlp(self.avg_pool(x).view(b, c))
        max_out = self.mlp(self.max_pool(x).view(b, c))
        y = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * y

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        return x * self.sigmoid(y)

class CBAM(nn.Module):
    def __init__(self, channel, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(channel, reduction)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x

# 带注意力的 BasicBlock
class SEBasicBlock(BasicBlock):
    def __init__(self, *args, reduction=16, **kwargs):
        super().__init__(*args, **kwargs)
        self.se = SEBlock(self.conv2.out_channels, reduction=reduction)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class CbamBasicBlock(BasicBlock):
    def __init__(self, *args, reduction=16, kernel_size=7, **kwargs):
        super().__init__(*args, **kwargs)
        self.cbam = CBAM(self.conv2.out_channels, reduction=reduction, kernel_size=kernel_size)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.cbam(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

# 加载预训练权重的辅助函数
def _load_pretrained_weights(model: nn.Module, arch: str):
    """根据 arch 从 torchvision 官方预训练权重中迁移参数到自定义模型（忽略注意力新层）"""
    from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights
    if arch == 'resnet18':
        weights = ResNet18_Weights.IMAGENET1K_V1
        pretrained_model = resnet18(weights=weights)
    elif arch == 'resnet34':
        weights = ResNet34_Weights.IMAGENET1K_V1
        pretrained_model = resnet34(weights=weights)
    else:
        raise ValueError(f"No pretrained mapping for {arch}")

    pretrained_dict = pretrained_model.state_dict()
    # 删除全连接层，避免类别数不匹配
    del pretrained_dict['fc.weight']
    del pretrained_dict['fc.bias']

    # 加载到自定义模型（strict=False 忽略新增的注意力层）
    missing, unexpected = model.load_state_dict(pretrained_dict, strict=False)
    print(f"预训练权重已加载，缺失键: {len(missing)}（注意力层），意外键: {len(unexpected)}")
    return model

# 构建手册注意力 ResNet
def _resnet_with_attention(arch, pretrained, num_classes, **kwargs):
    if arch.startswith('se_'):
        block = SEBasicBlock
        base_arch = 'resnet18' if '18' in arch else 'resnet34'
        layers = [2,2,2,2] if '18' in arch else [3,4,6,3]
    elif arch.startswith('cbam_'):
        block = CbamBasicBlock
        base_arch = 'resnet18' if '18' in arch else 'resnet34'
        layers = [2,2,2,2] if '18' in arch else [3,4,6,3]
    else:
        raise NotImplementedError

    model = ResNet(block, layers, num_classes=num_classes, **kwargs)

    if pretrained:
        _load_pretrained_weights(model, base_arch)

    model.classifier_name = 'fc'
    return model

# ViT / Swin 通过 timm 
def _get_timm_model(model_name, num_classes, pretrained):
    if not HAS_TIMM:
        raise ImportError("timm not installed. Please install timm to use this model.")
    
    # 特殊处理：使用本地预训练权重的模型
    local_weight_map = {
        'vit_tiny_patch16_224': 'weights/model.safetensors',
        # 将来如果有其他模型也要用本地权重，在这里添加
    }
    
    if pretrained and model_name in local_weight_map:
        model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        weight_path = os.path.join(os.path.dirname(__file__), local_weight_map[model_name])
        state_dict = load_file(weight_path)
        
        # 删除预训练权重中的分类头参数，避免形状不匹配
        for k in list(state_dict.keys()):
            if k.startswith('head'):
                del state_dict[k]
        
        # 使用 strict=False 加载，忽略缺失的分类头（它已在模型中随机初始化）
        model.load_state_dict(state_dict, strict=False)
    
    # 确定分类头名称（保持不变）
    if hasattr(model, 'head'):
        model.classifier_name = 'head'
    elif hasattr(model, 'fc'):
        model.classifier_name = 'fc'
    else:
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                model.classifier_name = name.split('.')[-1]
                break
        else:
            model.classifier_name = 'head'
    return model

# 统一入口
def build_model(arch: str, num_classes: int = 37, pretrained: bool = True):
    # 标准 ResNet
    if arch in ['resnet18', 'resnet34']:
        from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights
        if arch == 'resnet18':
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = resnet18(weights=weights)
        else:
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            model = resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        model.classifier_name = 'fc'
        return model

    # 手动注意力 ResNet
    elif arch.startswith('se_') or arch.startswith('cbam_'):
        return _resnet_with_attention(arch, pretrained, num_classes)

    # ViT / Swin (timm)
    elif arch == 'vit_tiny':
        return _get_timm_model('vit_tiny_patch16_224', num_classes, pretrained)
    elif arch == 'swin_t':
        return _get_timm_model('swin_tiny_patch4_window7_224', num_classes, pretrained)

    else:
        raise ValueError(f"Unknown architecture: {arch}")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_archs = ['resnet18', 'se_resnet18', 'cbam_resnet18']
    if HAS_TIMM:
        test_archs += ['vit_tiny']

    for arch in test_archs:
        print(f"\n测试 {arch}")
        try:
            model = build_model(arch, num_classes=37, pretrained=False).to(device)
            x = torch.randn(2, 3, 224, 224).to(device)
            y = model(x)
            print(f"输出形状: {y.shape}")
            cls_name = getattr(model, 'classifier_name', 'unknown')
            print(f"分类器层名: {cls_name}")
            # 验证分类器存在
            getattr(model, cls_name)
            print("通过")
        except Exception as e:
            print(f"失败: {e}")