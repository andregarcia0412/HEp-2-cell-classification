import json
from pathlib import Path

import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

RUN_DIR = Path("outputs/20260814-125123-block")

metrics = json.loads((RUN_DIR / "per_class_metrics.json").read_text())
class_names = metrics["class_names"]
counts = np.array(metrics["confusion_counts"])

display = ConfusionMatrixDisplay(counts, display_labels=class_names)
display.plot(cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False)
display.ax_.set_title("Confusion matrix")
display.figure_.tight_layout()

save_path = RUN_DIR / "confusion_matrix_counts.png"
display.figure_.savefig(save_path, dpi=150)
print(f"Confusion matrix saved to: {save_path}")
