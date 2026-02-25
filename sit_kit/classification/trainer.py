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
    probs: np.ndarray   # shape (N, 2)
    gts:   np.ndarray
    idx:   np.ndarray   # validation indices order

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
            proba = self.clf.predict_proba(Xva)[0]

            preds.append(p[0])
            probs.append(proba)
            gts.append(int(yva.iloc[0]))
            idxs.append(va[0])

        return CVResult(
            preds=np.array(preds),
            probs=np.vstack(probs),
            gts=np.array(gts),
            idx=np.array(idxs),
        )
