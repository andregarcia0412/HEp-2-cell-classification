import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from datasets.lupus_dataset import LupusDataset
from datasets.splits import block_split, random_split
from models.densenet121 import create_model, param_groups
from training.evaluate import metrics, plot_confusion_matrix, plot_history
from training.train import test_step, train_step
from transforms.transforms import test_transform, train_transform

SPLIT_MODE = "block"
EPOCHS = 40
BATCH_SIZE = 32
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
PATIENCE = 10
NUM_WORKERS = 8
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)
if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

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


def subset(indices, transform):
    return LupusDataset(
        [image_paths[i] for i in indices], [labels[i] for i in indices], transform
    )


train_dataset = subset(train_idx, train_transform())
val_dataset = subset(val_idx, test_transform())
test_dataset = subset(test_idx, test_transform())

loader_kwargs = dict(
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=device.type == "cuda",
    persistent_workers=NUM_WORKERS > 0,
)
train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

print(f"Device: {device} | split: {SPLIT_MODE}")
print(
    f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}"
)

train_labels = [labels[i] for i in train_idx]
counts = np.bincount(train_labels, minlength=len(class_names))
class_weight = torch.tensor(
    len(train_labels) / (len(class_names) * counts), dtype=torch.float32
)

model = create_model(num_classes=len(class_names)).to(device)
loss_fn = nn.CrossEntropyLoss(
    weight=class_weight.to(device), label_smoothing=LABEL_SMOOTHING
)
optimizer = torch.optim.AdamW(
    param_groups(model, HEAD_LR, BACKBONE_LR), weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler(device.type) if device.type == "cuda" else None

run_dir = Path("outputs") / f"{time.strftime('%Y%m%d-%H%M%S')}-{SPLIT_MODE}"
run_dir.mkdir(parents=True, exist_ok=True)
best_path = run_dir / "best.pth"

history = []
best_f1, best_epoch = -1.0, -1

try:
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_step(
            model, train_loader, loss_fn, optimizer, device, scaler
        )
        val_loss, y_true, y_pred = test_step(model, val_loader, loss_fn, device)
        val = metrics(y_true, y_pred)
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val["acc"],
                "val_macro_f1": val["macro_f1"],
            }
        )
        print(
            f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.2f}% "
            f"| val loss {val_loss:.4f} acc {val['acc']:.2f}% macro-F1 {val['macro_f1']:.2f}%"
        )

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            torch.save(model.state_dict(), best_path)
        elif epoch - best_epoch >= PATIENCE:
            print(f"Early stopping (best epoch: {best_epoch})")
            break

except KeyboardInterrupt:
    print("\nTraining interrupted")

if best_epoch < 0:
    print("No epochs concluded")
    raise SystemExit

print(f"\nBest epoch: {best_epoch} (val macro-F1 {best_f1:.2f}%)")
print(f"Checkpoint: {best_path}")

model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
test_loss, y_true, y_pred = test_step(model, test_loader, loss_fn, device)
test = metrics(y_true, y_pred)

print(
    f"\nTest | loss {test_loss:.4f} | acc {test['acc']:.2f}% "
    f"| macro-F1 {test['macro_f1']:.2f}% | MCA {test['mca']:.2f}%\n"
)

plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    normalize="true",
    save_path=run_dir / "confusion_matrix.png",
)
plot_history(history, save_path=run_dir / "history.png")

(run_dir / "results.json").write_text(
    json.dumps(
        {
            "split_mode": SPLIT_MODE,
            "seed": SEED,
            "best_epoch": best_epoch,
            "test": test,
            "history": history,
        },
        indent=2,
    )
)
