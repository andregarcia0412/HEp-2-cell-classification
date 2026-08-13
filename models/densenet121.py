from torchvision.models import densenet121, DenseNet121_Weights
from torch import nn


def create_model(
    num_classes=6, weights=DenseNet121_Weights.DEFAULT, freeze_backbone=False
):
    model = densenet121(weights=weights)

    model.features.requires_grad_(not freeze_backbone)

    model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    return model


def param_groups(model, head_lr, backbone_lr):
    return [
        {"params": model.features.parameters(), "lr": backbone_lr},
        {"params": model.classifier.parameters(), "lr": head_lr},
    ]
