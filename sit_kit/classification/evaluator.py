from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    RocCurveDisplay,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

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
        y_true = np.asarray(r["gts"])
        probs = np.asarray(r["probs"])
        classes = np.asarray(r.get("classes", np.arange(probs.shape[1] if probs.ndim == 2 else 0)))
        if probs.ndim != 2 or len(y_true) != probs.shape[0]:
            continue

        n_classes = probs.shape[1]
        if n_classes == 2:
            pos_label = classes[1] if len(classes) > 1 else 1
            RocCurveDisplay.from_predictions(
                y_true,
                probs[:, 1],
                name=name,
                ax=ax,
                pos_label=pos_label,
            )
        else:
            # Multiclass: plot micro-average ROC curve and report macro/micro AUC in legend.
            y_bin = label_binarize(y_true, classes=classes)
            fpr, tpr, _ = roc_curve(y_bin.ravel(), probs.ravel())
            auc_micro = roc_auc_score(y_bin, probs, average="micro", multi_class="ovr")
            auc_macro = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
            ax.plot(fpr, tpr, label=f"{name} (micro={auc_micro:.3f}, macro={auc_macro:.3f})")

    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_aspect("equal", "box")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save:
        plt.savefig(save, bbox_inches="tight", dpi=180)
    plt.show()
