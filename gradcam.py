from pathlib import Path

import numpy as np
import torch

from datasets.lupus_dataset import LupusDataset
from datasets.splits import block_split, random_split
from explain.gradcam import class_targets, compute_cams, plot_gradcam_grid
from models.densenet121 import create_model
from transforms.transforms import denormalize, test_transform

RUN_DIR = Path("outputs/20260814-125123-block")
SPLIT_MODE = "block"
SAMPLES_PER_CLASS = 3
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)
if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

dataset_path = Path("datasets/data")
class_names = ["Centromere", "Golgi", "Homogeneous", "NuMem", "Nucleolar", "Speckled"]

image_paths = []
labels = []

for label, class_name in enumerate(class_names):
    for image_path in sorted((dataset_path / class_name).iterdir()):
        image_paths.append(image_path)
        labels.append(label)

split = block_split if SPLIT_MODE == "block" else random_split
train_idx, val_idx, test_idx = split(image_paths, labels, seed=SEED)

print(f"Device: {device} | split: {SPLIT_MODE}")
print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

rng = np.random.default_rng(SEED)
selected = []
for label in range(len(class_names)):
    candidates = [i for i in test_idx if labels[i] == label]
    selected.extend(rng.choice(candidates, SAMPLES_PER_CLASS, replace=False).tolist())

dataset = LupusDataset(
    [image_paths[i] for i in selected],
    [labels[i] for i in selected],
    test_transform(),
)
images = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)
y_true = np.array([labels[i] for i in selected])

model = create_model(num_classes=len(class_names), weights=None)
model.load_state_dict(
    torch.load(RUN_DIR / "best.pth", map_location=device, weights_only=True)
)
model.to(device).eval()

with torch.no_grad():
    probabilities = model(images).softmax(dim=1)

y_pred = probabilities.argmax(dim=1).cpu().numpy()
confidence = probabilities.max(dim=1).values.cpu().numpy()

print(f"Samples: {len(selected)} | correct: {int((y_true == y_pred).sum())}")

cams = compute_cams(model, images, [model.features.norm5], class_targets(y_pred))

plot_gradcam_grid(
    denormalize(images),
    cams,
    y_true,
    y_pred,
    confidence,
    class_names,
    columns=SAMPLES_PER_CLASS,
    save_path=RUN_DIR / "gradcam.png",
)
