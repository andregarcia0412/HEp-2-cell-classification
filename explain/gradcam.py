import matplotlib.pyplot as plt
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def compute_cams(model, images, target_layers, targets=None):
    with GradCAM(model=model, target_layers=target_layers) as cam:
        return cam(input_tensor=images, targets=targets)


def class_targets(predictions):
    return [ClassifierOutputTarget(int(p)) for p in predictions]


def plot_gradcam_grid(
    images, cams, y_true, y_pred, probabilities, class_names, columns, save_path=None
):
    rows = len(images) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(2.4 * columns, 2.9 * rows), squeeze=False
    )

    for i, ax in enumerate(axes.flat):
        rgb = images[i].permute(1, 2, 0).numpy().astype(np.float32)
        ax.imshow(show_cam_on_image(rgb, cams[i], use_rgb=True))
        ax.set_title(
            f"true={class_names[y_true[i]]}\npred={class_names[y_pred[i]]} "
            f"({probabilities[i]:.2f})",
            fontsize=8,
            color="black" if y_true[i] == y_pred[i] else "tab:red",
        )
        ax.axis("off")

    for row, ax in enumerate(axes[:, 0]):
        ax.text(
            -0.08,
            0.5,
            class_names[y_true[row * columns]],
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10,
        )

    figure.suptitle("Grad-CAM (predicted class)")
    figure.tight_layout()

    if save_path:
        figure.savefig(save_path, dpi=150)
        print(f"Grad-CAM saved to: {save_path}")
    else:
        plt.show()

    return figure
