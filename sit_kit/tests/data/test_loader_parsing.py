import pandas as pd
from sit_kit.data.loader import SITDatasetConfig, DatasetLoader
from sit_kit.data.types import SITVersion

def test_parsing_and_filtering(tiny_pc_adult):
    root, labels = tiny_pc_adult
    cfg = SITDatasetConfig(
        name="TEST",
        path=root,
        raw=root / "raw",
        corrected=root / "processed" / "corrected",
        sit_version=SITVersion.PC_ADULT,
        label_fn=lambda: labels,  # no-arg, per your design
    )
    loader = DatasetLoader(cfg, load_raw=False, only_labeled=True)
    df = loader.load()
    assert set(df["id"]) == {"ID001", "ID002"}
    assert df["clip"].eq("2").all()
