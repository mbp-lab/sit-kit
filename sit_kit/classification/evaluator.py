from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, RocCurveDisplay

def print_report(name: str, gts, preds):
    print(f"\n=== {name} ===")
    print(classification_report(gts, preds))
    print("Confusion matrix:\n", confusion_matrix(gts, preds))

def plot_rocs(results: Dict[str, dict], title: str = "ROC (per modality + all)", save: Optional[str] = None):
    """
    results: { modality_name: {"gts": ..., "probs": ...}, ... }
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    for name, r in results.items():
        RocCurveDisplay.from_predictions(
            r["gts"],
            np.array(r["probs"])[:, 1],
            name=name,
            ax=ax,
        )

    ax.plot([0, 1], [0, 1], "k--", label="Chance (0.5)")
    ax.set_aspect("equal", "box")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save:
        plt.savefig(save, bbox_inches="tight", dpi=180)
    plt.show()
