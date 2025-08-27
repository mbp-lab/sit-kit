from pathlib import Path
import pandas as pd
from typing import List

from sit_kit.data.types import SITVersion
from sit_kit.data.loader import SITDatasetConfig

DATA_FOLDER = Path("/data")  # adjust locally

def dummy_labels() -> pd.DataFrame:
    # Document required columns
    return pd.DataFrame(columns=["id"])

SIT_DATASETS = {
    "SIT_TEST": SITDatasetConfig(
        name="SIT_TEST",
        path=DATA_FOLDER / "sit_dataset",
        raw=DATA_FOLDER / "sit_dataset/raw",
        corrected=DATA_FOLDER / "sit_dataset/processed/corrected",
        sit_version=SITVersion.PC_ADULT,
        label_fn=dummy_labels,
        blacklist=[],
        # video_extensions default by version
        # processed inferred as path/'processed'
        # id_pattern default regex
    ),
}

def initialize_active_datasets(active: List[str] = ["SIT_TEST"]):
    active_datasets = {k: SIT_DATASETS[k] for k in active if k in SIT_DATASETS}
    return active_datasets
