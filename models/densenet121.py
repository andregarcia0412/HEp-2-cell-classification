from torchvision.models import densenet121, DenseNet121_Weights
from torch import nn


def create_model(num_classes=6, weights=DenseNet121_Weights.DEFAULT):
    model = densenet121(weights=weights)

    model.requires_grad_(False)

    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.classifier.requires_grad_(True)

    return model
