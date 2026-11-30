"""Model definition: torchvision MobileNetV3-Small, ImageNet-initialised, 1-logit binary head (spoof = positive)."""
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    """Backbone + `classifier = Linear(576,1024) -> Hardswish -> Dropout -> Linear(1024,1)`.
    Only the final Linear is replaced (1000 ImageNet classes -> 1 live/spoof logit); everything else
    is the stock torchvision architecture. ImageNet weights are generic pretraining, NOT an FAS checkpoint."""
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[2] = nn.Dropout(p=dropout, inplace=True)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    return m


def logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x).squeeze(1)          # [B]; sigmoid(logit) = P(spoof)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
