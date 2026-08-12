import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report


def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc


def predict_all(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
):
    y_true, y_pred = [], []

    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            X = X.to(device)

            pred = model(X).argmax(dim=1)

            y_true.append(y)
            y_pred.append(pred.cpu())

    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


def plot_confusion_matrix(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    class_names,
    device: torch.device,
    normalize=None,
    save_path=None,
):
    y_true, y_pred = predict_all(model, data_loader, device)

    print(classification_report(y_true, y_pred, target_names=class_names))

    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=class_names,
        normalize=normalize,
        cmap="Blues",
        xticks_rotation=45,
        values_format=".2f" if normalize else "d",
        colorbar=False,
    )
    display.ax_.set_title("Confusion matrix")
    display.figure_.tight_layout()

    if save_path:
        display.figure_.savefig(save_path, dpi=150)
        print(f"Confusion matrix saved to: {save_path}")
    else:
        plt.show()

    return display
