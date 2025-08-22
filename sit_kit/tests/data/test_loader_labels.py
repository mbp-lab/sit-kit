import pandas as pd
from sit_kit.data.loader import SITDatasetConfig, DatasetLoader
from sit_kit.data.types import SITVersion

def test_unlabeled_filtered(tmp_path):
    root = tmp_path / "ds"
    (root / "processed" / "corrected").mkdir(parents=True)
    (root / "processed" / "corrected" / "ID001_part_2.mkv").write_text("x")
    (root / "processed" / "corrected" / "ID002_part_2.mkv").write_text("x")

    cfg = SITDatasetConfig(
        name="TEST",
        path=root,
        raw=root / "raw",
        corrected=root / "processed" / "corrected",
        sit_version=SITVersion.PC_ADULT,
        label_fn=lambda: pd.DataFrame({"id": ["ID001"]}),  # ID002 unlabeled
    )
    loader = DatasetLoader(cfg, load_raw=False, only_labeled=True)
    df = loader.load()
    assert set(df["id"]) == {"ID001"}
