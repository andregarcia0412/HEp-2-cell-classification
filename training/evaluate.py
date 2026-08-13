import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)


def metrics(y_true, y_pred):
    return {
        "acc": float(100 * accuracy_score(y_true, y_pred)),
        "macro_f1": float(100 * f1_score(y_true, y_pred, average="macro")),
        "mca": float(100 * balanced_accuracy_score(y_true, y_pred)),
    }


def plot_confusion_matrix(y_true, y_pred, class_names, normalize=None, save_path=None):
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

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


def plot_history(history, save_path=None):
    epochs = [h["epoch"] for h in history]
    figure, (loss_ax, score_ax) = plt.subplots(1, 2, figsize=(11, 4))

    loss_ax.plot(epochs, [h["train_loss"] for h in history], label="train")
    loss_ax.plot(epochs, [h["val_loss"] for h in history], label="val")
    loss_ax.set(xlabel="epoch", ylabel="loss", title="Loss")
    loss_ax.legend()

    score_ax.plot(epochs, [h["train_acc"] for h in history], label="train acc")
    score_ax.plot(epochs, [h["val_acc"] for h in history], label="val acc")
    score_ax.plot(epochs, [h["val_macro_f1"] for h in history], label="val macro-F1")
    score_ax.set(xlabel="epoch", ylabel="%", title="Accuracy / macro-F1")
    score_ax.legend()

    figure.tight_layout()

    if save_path:
        figure.savefig(save_path, dpi=150)
        print(f"History saved to: {save_path}")
    else:
        plt.show()

    return figure
