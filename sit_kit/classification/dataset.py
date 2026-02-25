from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
# from examples.sit.notebooks.explainable_classification import modalities

LABEL_GUESS = ["ASC", "SITCondition.ASD", "ASD", "label"]

def _guess_label_column(df: pd.DataFrame, prefer: Optional[str] = None) -> str:
    if prefer and prefer in df.columns:
        return prefer
    for name in LABEL_GUESS:
        if name in df.columns:
            return name
    raise ValueError(f"Could not find a label column in {LABEL_GUESS}. Columns: {list(df.columns)[:20]} ...")

@dataclass
class ClassificationDataset:
    """
    Loads all per-dataset feature CSVs, concatenates them, and exposes:
      - X_all: feature matrix for 'all' (early fusion)
      - X_modality[mod]: per-modality matrices
      - y: labels
    """
    data: pd.DataFrame
    y_col: str
    modalities: Tuple[str, ...] = ("facial", "gaze", "head", "audio", "mimicry")
    # modalities: Tuple[str, ...] = ("facial", "gaze", "head", "audio")
    # modalities: Tuple[str, ...] = ("facial", "gaze", "head", "audio", "HR")

    @classmethod
    def from_cfgs(cls, cfgs: List, version_tag: str = "v1", label_col_prefer: Optional[str] = None):
        """
        Expects each cfg to have cfg.processed / f"classification_features_{version_tag}.csv"
        """
        data = []
        for cfg in cfgs:
            path = cfg.processed / f"classification_features_{version_tag}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df["__dataset__"] = cfg.name
            data.append(df)
        if not data:
            raise FileNotFoundError("No classification feature files found for the active datasets.")
        data = pd.concat(data, ignore_index=True)

        from sit_kit.data.types import SITCondition
        data = data[(data["SITCondition.ASD"] == 1) | (data["SITCondition.HG"] == 1)]

        # data = data.head(5)

        y_col = _guess_label_column(data, label_col_prefer)
        if data[y_col].dtype != "int64" and data[y_col].dtype != "int32":
            data[y_col] = data[y_col].astype(int)



        # drop obvious non-features
        drop_like = ["id", "__dataset__"]
        features = data.drop(columns=[c for c in drop_like if c in data.columns])

        # build modality masks
        modality_cols = {m: [c for c in features.columns if c.startswith(m)] for m in cls.modalities}
        # “all” = every column except label
        # all_cols = [c for c in features.columns if c != y_col]
        all_cols = [c for cols in modality_cols.values() for c in cols]

        obj = cls(data=data, y_col=y_col)
        obj.X_all = features[all_cols]
        obj.X_modality = {m: features[modality_cols[m]] for m in obj.modalities}
        obj.ids = data["id"] if "id" in data.columns else pd.Series(range(len(data)), name="id")
        obj.y = data[y_col]
        return obj
