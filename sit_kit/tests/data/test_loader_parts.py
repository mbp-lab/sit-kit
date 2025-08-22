import pandas as pd
from sit_kit.data.loader import SITDatasetConfig, DatasetLoader
from sit_kit.data.types import SITVersion

def test_incomplete_participant_is_dropped(tiny_pc_adult):
    root, labels = tiny_pc_adult
    # remove one clip → participant should be dropped
    (root / "processed" / "corrected" / "ID002_part_2.mkv").unlink()

    cfg = SITDatasetConfig(
        name="TEST",
        path=root,
        raw=root / "raw",
        corrected=root / "processed" / "corrected",
        sit_version=SITVersion.PC_ADULT,
        label_fn=lambda: labels,
    )
    loader = DatasetLoader(cfg, load_raw=False, only_labeled=True)
    df = loader.load()
    assert set(df["id"]) == {"ID001"}
