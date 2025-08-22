import pandas as pd
import pytest

@pytest.fixture
def tiny_pc_adult(tmp_path):
    # build a tiny dataset tree in a temp folder
    root = tmp_path / "ds"
    (root / "raw").mkdir(parents=True)
    (root / "processed" / "corrected").mkdir(parents=True)

    # files expected by PC_ADULT (clip "2")
    for pid in ["ID001", "ID002"]:
        (root / "processed" / "corrected" / f"{pid}_part_2.mkv").write_text("x")

    labels = pd.DataFrame({"id": ["ID001", "ID002"]})
    return root, labels
