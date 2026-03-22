from types import SimpleNamespace

import pandas as pd

from sit_kit.classification.data import (
    build_clean_multiclass_subset,
    filter_multilabel_training_frame,
    load_classification_table_from_cfgs,
    select_feature_columns_for_ablation,
)


def test_load_classification_table_from_cfgs_excludes_targets_from_features(tmp_path):
    processed_dir = tmp_path / "dataset_a" / "processed"
    processed_dir.mkdir(parents=True)
    feature_path = processed_dir / "classification_features_vtest.csv"
    pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "SITCondition.ASD": [1, 0, 0],
            "SITCondition.ADHD": [0, 1, 0],
            "SITCondition.MDD": [0, 0, 0],
            "SITCondition.SAD": [0, 0, 0],
            "SITCondition.OTHER": [0, 0, 1],
            "SITCondition.MULT": ["ASD", "ADHD", "OTHER"],
            "facial_feature_1": [0.1, 0.2, 0.3],
            "audio_feature_1": [1.0, 2.0, 3.0],
            "non_numeric_note": ["a", "b", "c"],
        }
    ).to_csv(feature_path, index=False)

    cfg = SimpleNamespace(name="DATASET_A", processed=processed_dir)
    table = load_classification_table_from_cfgs([cfg], version_tag="vtest")

    assert set(table.target_labels) == {"ASD", "ADHD", "MDD", "SAD"}
    assert set(table.feature_cols) == {"facial_feature_1", "audio_feature_1"}
    assert "__dataset__" in table.data.columns
    assert table.data["__dataset__"].tolist() == ["DATASET_A"] * 3
    assert table.data["n_target_labels"].tolist() == [1, 1, 0]
    assert table.data["is_clear_case"].tolist() == [True, True, False]
    assert table.data["is_other_present"].tolist() == [False, False, True]


def test_build_clean_multiclass_subset_keeps_single_diagnosis_and_controls():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "ASD": [1, 0, 0, 1, 0, 0],
            "ADHD": [0, 1, 0, 1, 0, 0],
            "MDD": [0, 0, 1, 0, 0, 0],
            "SAD": [0, 0, 0, 0, 1, 0],
            "OTHER": [0, 0, 0, 0, 0, 1],
            "feature_a": [1, 2, 3, 4, 5, 6],
        }
    )

    subset = build_clean_multiclass_subset(frame)

    assert subset["id"].tolist() == ["P1", "P2", "P3", "P5"]
    assert subset["multiclass_target"].tolist() == ["ASD", "ADHD", "MDD", "SAD"]

    control_row = pd.DataFrame(
        {
            "id": ["P7"],
            "ASD": [0],
            "ADHD": [0],
            "MDD": [0],
            "SAD": [0],
            "OTHER": [0],
            "feature_a": [7],
        }
    )
    subset_with_control = build_clean_multiclass_subset(pd.concat([frame, control_row], ignore_index=True))

    assert "P7" in subset_with_control["id"].tolist()
    assert "CON" in subset_with_control["multiclass_target"].tolist()


def test_filter_multilabel_training_frame_keeps_only_controls_and_clear_cases():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4"],
            "ASD": [1, 1, 0, 0],
            "ADHD": [0, 1, 0, 0],
            "MDD": [0, 0, 0, 0],
            "SAD": [0, 0, 0, 0],
            "OTHER": [0, 0, 1, 0],
        }
    )

    filtered = filter_multilabel_training_frame(frame, training_regime="clear")

    assert filtered["id"].tolist() == ["P1", "P4"]


def test_select_feature_columns_for_ablation_uses_modality_prefixes():
    feature_cols = [
        "facial_au_mean",
        "gaze_fixation_mean",
        "head_pitch_mean",
        "audio_mfcc_1",
        "mimicry_smile_corr",
    ]

    assert select_feature_columns_for_ablation(feature_cols, ablation_name="no_mimicry") == [
        "facial_au_mean",
        "gaze_fixation_mean",
        "head_pitch_mean",
        "audio_mfcc_1",
    ]
    assert select_feature_columns_for_ablation(feature_cols, ablation_name="audio_only") == [
        "audio_mfcc_1",
    ]
    assert select_feature_columns_for_ablation(feature_cols, ablation_name="facial_gaze_only") == [
        "facial_au_mean",
        "gaze_fixation_mean",
    ]
