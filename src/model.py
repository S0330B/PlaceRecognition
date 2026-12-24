
import torch
import torch.nn as nn
from torchvision import models


class PlaceRecognitionModel(nn.Module):
    """
    Pretrained ResNet18 used as an image feature extractor.

    The final ImageNet classification layer is removed.
    Output: normalized 512-dimensional feature descriptors.
    """

    def __init__(self):
        super().__init__()

        self.feature_dim = 512

        weights = models.ResNet18_Weights.DEFAULT
        resnet = models.resnet18(weights=weights)

        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-1]
        )

    def forward(self, images):

        features = self.feature_extractor(images)

        features = torch.flatten(features, 1)

        features = nn.functional.normalize(
            features,
            p=2,
            dim=1
        )

        return features
