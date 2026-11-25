"""RGB-only ResNet-18 models and inference for AIP304 CW2.

The generic initialisation is torchvision ResNet18_Weights.IMAGENET1K_V1.
There are no PlantSeg-specific weights, filenames or host inputs in the model.
"""
from __future__ import annotations

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms


WEIGHTS_ID = "torchvision.models.ResNet18_Weights.IMAGENET1K_V1"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # MPS does not implement every deterministic kernel. Warnings are recorded
    # rather than claiming bitwise reproducibility across hardware backends.
    torch.use_deterministic_algorithms(True, warn_only=True)


def image_transform(image_size: int = 224, augmentation: bool = False):
    """Keep the full frame; resizing may distort aspect ratio but never crops."""
    operations = [transforms.Resize((image_size, image_size), antialias=True)]
    if augmentation:
        operations += [transforms.RandomHorizontalFlip(0.5),
                       transforms.ColorJitter(brightness=0.1, contrast=0.1,
                                              saturation=0.1, hue=0.02)]
    operations += [transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)]
    return transforms.Compose(operations)


def read_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class PlantClassifier(nn.Module):
    """A frozen ResNet stem/stages 1-3 with an optional trainable stage 4."""

    def __init__(self, num_classes: int, fine_tune: bool = False,
                 pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.fine_tune = fine_tune
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.fc.parameters():
            parameter.requires_grad = True
        if fine_tune:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # Freezing parameters alone would still update BatchNorm statistics.
        for layer in (self.backbone.conv1, self.backbone.bn1,
                      self.backbone.layer1, self.backbone.layer2, self.backbone.layer3):
            layer.eval()
        if not self.fine_tune:
            self.backbone.layer4.eval()
        return self

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Deterministic frozen features; only RGB pixels are consumed."""
        with torch.no_grad():
            x = self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(
                self.backbone.conv1(images))))
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            return self.backbone.layer3(x)

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        x = self.backbone.layer4(features)
        x = torch.flatten(self.backbone.avgpool(x), 1)
        return self.backbone.fc(x)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.encode(images))


def load_predictor(checkpoint_path: str | Path, device: str = "auto"):
    """Load a locally produced checkpoint; returns model, names, device."""
    target = choose_device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    model = PlantClassifier(len(class_names), checkpoint["config"]["fine_tune"],
                            pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target).eval()
    return model, class_names, target


def predict_image(image: str | Path | Image.Image, model: PlantClassifier,
                  class_names: list[str], device: str | torch.device,
                  image_size: int = 224, top_k: int = 5) -> list[dict]:
    """Predict from one RGB image; scores are uncalibrated softmax probabilities."""
    rgb = read_rgb(image) if isinstance(image, (str, Path)) else ImageOps.exif_transpose(image).convert("RGB")
    x = image_transform(image_size)(rgb).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        probabilities = model(x).softmax(dim=1)[0].cpu()
    values, indices = probabilities.topk(min(top_k, len(class_names)))
    return [{"class_id": int(i), "class_name": class_names[int(i)],
             "probability": float(p)} for p, i in zip(values, indices)]
