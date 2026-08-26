import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from datasets.lupus_dataset import LupusDataset
from datasets.splits import block_split, random_split
from models.densenet121 import create_model
from transforms.transforms import test_transform

RUN_DIR = Path("outputs/20260814-125123-block")
SPLIT_MODE = "block"
SEED = 42
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)

dataset_path = Path("datasets/data")
class_names = ["Centromere", "Golgi", "Homogeneous", "NuMem", "Nucleolar", "Speckled"]

image_paths, labels = [], []
for label, class_name in enumerate(class_names):
    for image_path in sorted((dataset_path / class_name).iterdir()):
        image_paths.append(image_path)
        labels.append(label)

split = block_split if SPLIT_MODE == "block" else random_split
train_idx, val_idx, test_idx = split(image_paths, labels, seed=SEED)
print(f"Device: {device} | split: {SPLIT_MODE}")
print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

test_dataset = LupusDataset(
    [image_paths[i] for i in test_idx],
    [labels[i] for i in test_idx],
    test_transform(),
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
)

model = create_model(num_classes=len(class_names), weights=None)
model.load_state_dict(
    torch.load(RUN_DIR / "best.pth", map_location=device, weights_only=True)
)
model.to(device).eval()

y_true, y_pred, confidences = [], [], []
with torch.no_grad():
    for i, (images, targets) in enumerate(test_loader):
        probabilities = model(images.to(device)).softmax(dim=1)
        y_pred.extend(probabilities.argmax(dim=1).cpu().tolist())
        confidences.extend(probabilities.max(dim=1).values.cpu().tolist())
        y_true.extend(targets.tolist())
        print(f"  batch {i + 1}/{len(test_loader)}", end="\r", flush=True)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
confidences = np.array(confidences)

print("\n\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

counts = confusion_matrix(y_true, y_pred)
print("=== CONFUSION MATRIX (ABS COUNTING) ===")
header = f"{'true\\pred':>14}" + "".join(f"{n[:9]:>10}" for n in class_names)
print(header)
for name, row in zip(class_names, counts):
    print(f"{name:>14}" + "".join(f"{v:>10}" for v in row))

print("\n=== AVERAGE CONFIDENCE ===")
for label, name in enumerate(class_names):
    mask = y_true == label
    hit = mask & (y_true == y_pred)
    miss = mask & (y_true != y_pred)
    print(
        f"{name:>14}  n={mask.sum():>5}  correct={hit.sum():>5} "
        f"conf={confidences[hit].mean():.3f}  errors={miss.sum():>4} "
        f"conf={confidences[miss].mean():.3f}"
        if miss.sum()
        else f"{name:>14}  n={mask.sum():>5}  correct={hit.sum():>5} "
        f"conf={confidences[hit].mean():.3f}  errors=0"
    )

report = classification_report(
    y_true, y_pred, target_names=class_names, digits=4, output_dict=True
)
out = {
    "run_dir": str(RUN_DIR),
    "split_mode": SPLIT_MODE,
    "seed": SEED,
    "n_test": int(len(y_true)),
    "class_names": class_names,
    "per_class": report,
    "confusion_counts": counts.tolist(),
    "mean_confidence_correct": float(confidences[y_true == y_pred].mean()),
    "mean_confidence_wrong": float(confidences[y_true != y_pred].mean()),
}
dest = RUN_DIR / "per_class_metrics.json"
dest.write_text(json.dumps(out, indent=2))
print(f"\nSaved at: {dest}")
