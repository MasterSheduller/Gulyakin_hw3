import timm
import torch.nn as nn


class TimmClassifier(nn.Module):
    """Обёртка: backbone + своя голова. head всегда nn.Sequential с Linear."""
    def __init__(self, backbone: nn.Module, in_features: int,
                 num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        feats = self.backbone(x)      # (N, in_features)
        return self.head(feats)


def build_model(name: str, num_classes: int, pretrained: bool = True,
                dropout: float = 0.2) -> nn.Module:
    backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
    return TimmClassifier(backbone, backbone.num_features, num_classes, dropout)


def freeze_backbone(model: nn.Module) -> None:
    for n, p in model.named_parameters():
        if not n.startswith('head.'):
            p.requires_grad = False


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True