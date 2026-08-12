import torch
from torch import nn
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.model_selection import train_test_split
from datasets.lupus_dataset import LupusDataset
from transforms.transforms import test_transform, train_transform
from models.densenet121 import create_model
from training.train import test_step, train_step
from training.evaluate import accuracy_fn, plot_confusion_matrix

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset_path = Path("datasets/data")
class_names = ["Centromere", "Golgi", "Homogeneous", "NuMem", "Nucleolar", "Speckled"]
labels_map = {class_name: i for i, class_name in enumerate(class_names)}

image_paths = []
labels = []

for class_name in class_names:
    class_dir = dataset_path / class_name

    for image_path in class_dir.iterdir():
        image_paths.append(image_path)
        labels.append(labels_map[class_name])

train_paths, test_paths, train_labels, test_labels = train_test_split(
    image_paths, labels, test_size=0.15, stratify=labels, random_state=42
)

train_dataset = LupusDataset(train_paths, train_labels, train_transform())

test_dataset = LupusDataset(test_paths, test_labels, test_transform())

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = create_model(num_classes=len(class_names)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    params=model.classifier.parameters(), lr=0.01, momentum=0.9, nesterov=True
)
epochs = 100

try:
    for epoch in range(epochs):
        print(f"Epoch: {epoch}")
        train_step(
            model=model,
            data_loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            accuracy_fn=accuracy_fn,
            device=device,
        )
        test_loss, test_acc = test_step(
            model, test_loader, loss_fn, accuracy_fn, device
        )

except KeyboardInterrupt:
    print("\nTraining interrupted")
finally:
    MODEL_PATH = Path("models")
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    MODEL_NAME = "lupus_classification_model.pth"
    MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

    print(f"Saving to: {MODEL_SAVE_PATH}")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)

    plot_confusion_matrix(
        model,
        test_loader,
        class_names,
        device,
        normalize="true",
        save_path="confusion_matrix.png",
    )
