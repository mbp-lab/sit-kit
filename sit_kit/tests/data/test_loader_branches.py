import pandas as pd
from sit_kit.data.loader import SITDatasetConfig, DatasetLoader
from sit_kit.data.types import SITVersion

def test_loader_no_files(tmp_path, caplog):
    root = tmp_path / "ds"
    (root / "processed" / "corrected").mkdir(parents=True)
    cfg = SITDatasetConfig(
        name="TEST",
        path=root,
        raw=root / "raw",
        corrected=root / "processed" / "corrected",
        sit_version=SITVersion.PC_ADULT,
        label_fn=lambda: pd.DataFrame({"id": []}),
    )
    dl = DatasetLoader(cfg, load_raw=False, only_labeled=True)
    df = dl.load()
    assert df.empty

def test_loader_blacklist_and_unlabeled(tmp_path):
    root = tmp_path / "ds"
    out = root / "processed" / "corrected"
    out.mkdir(parents=True)
    (out / "ID001_part_2.mkv").write_text("x")
    (out / "ID002_part_2.mkv").write_text("x")

    cfg = SITDatasetConfig(
        name="TEST",
        path=root,
        raw=root / "raw",
        corrected=out,
        sit_version=SITVersion.PC_ADULT,
        label_fn=lambda: pd.DataFrame({"id": ["ID001"]}),
        blacklist=["ID002"],
    )
    dl = DatasetLoader(cfg, load_raw=False, only_labeled=True)
    df = dl.load()
    assert set(df["id"]) == {"ID001"}
