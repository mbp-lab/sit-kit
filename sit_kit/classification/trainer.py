from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

@dataclass
class CVResult:
    preds: np.ndarray
    probs: np.ndarray   # shape (N, C)
    gts:   np.ndarray
    idx:   np.ndarray   # validation indices order
    classes: np.ndarray  # class order for probs columns

class Trainer:
    """
    Thin wrapper to do LOO CV with optional scaling and any sklearn-like classifier.
    The classifier MUST implement .fit(), .predict(), .predict_proba().
    """
    def __init__(self, clf, scale: bool = False):
        self.clf = clf
        self.scale = scale
        self.scaler = StandardScaler() if scale else None

    def loo(self, X: pd.DataFrame, y: pd.Series) -> CVResult:
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        classes = np.array(sorted(pd.Series(y).unique().tolist()))
        class_to_idx = {c: i for i, c in enumerate(classes)}
        loo = LeaveOneOut()
        preds, probs, gts, idxs = [], [], [], []

        for tr, va in tqdm(loo.split(X), total=len(X), desc="LOO"):
            Xtr, Xva = X.iloc[tr], X.iloc[va]
            ytr, yva = y.iloc[tr], y.iloc[va]

            if self.scale:
                Xtr = self.scaler.fit_transform(Xtr)
                Xva = self.scaler.transform(Xva)

            self.clf.fit(Xtr, ytr)
            p = self.clf.predict(Xva)
            proba_raw = self.clf.predict_proba(Xva)[0]
            fold_classes = np.array(getattr(self.clf, "classes_", classes))
            aligned_proba = np.zeros(len(classes), dtype=float)
            for j, cls_label in enumerate(fold_classes):
                if cls_label in class_to_idx:
                    aligned_proba[class_to_idx[cls_label]] = float(proba_raw[j])
            s = aligned_proba.sum()
            if s > 0:
                aligned_proba = aligned_proba / s

            preds.append(p[0])
            probs.append(aligned_proba)
            gts.append(int(yva.iloc[0]))
            idxs.append(va[0])

        return CVResult(
            preds=np.array(preds),
            probs=np.vstack(probs),
            gts=np.array(gts),
            idx=np.array(idxs),
            classes=classes,
        )
