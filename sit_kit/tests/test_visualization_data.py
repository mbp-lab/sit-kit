import numpy as np
import pandas as pd

from sit_kit.visualizations.config import GROUP_LABEL_COLUMN
from sit_kit.visualizations.data import (
    VisualizationDataBundle,
    filter_by_group,
    get_available_groups,
    normalize_label_frame,
    restrict_to_condition_groups,
)
from sit_kit.visualizations.gaze import compute_gaze_color_bounds
from sit_kit.visualizations.head import prepare_head_long
from sit_kit.visualizations.mimicry import (
    label_mimicry_feature,
    prepare_mimicry_long,
    resolve_mimicry_features,
)
from sit_kit.visualizations.voice import prepare_voice_long


def _labels_frame() -> pd.DataFrame:
    return normalize_label_frame(
        pd.DataFrame(
            {
                "id": ["ASD1", "MDD1", "COM1", "SAD1", "ADHD1", "HG1"],
                "SITCondition.ASD": [1, 0, 1, 0, 0, 0],
                "SITCondition.MDD": [0, 1, 1, 0, 0, 0],
                "SITCondition.SAD": [0, 0, 0, 1, 0, 0],
                "SITCondition.ADHD": [0, 0, 0, 0, 1, 0],
                "SITCondition.HG": [0, 0, 0, 0, 0, 1],
                "gender": ["female", "male", "female", "male", "female", "male"],
            }
        ),
        dataset_name="TEST",
    )


def test_normalize_label_frame_derives_groups_without_multiclass_column():
    labels = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "SITCondition.ASD": [1, 0, 1, 0, 0, 0],
            "SITCondition.MDD": [0, 1, 1, 0, 0, 0],
            "SITCondition.SAD": [0, 0, 0, 1, 0, 0],
            "SITCondition.ADHD": [0, 0, 0, 0, 1, 0],
            "SITCondition.HG": [0, 0, 0, 0, 0, 1],
        }
    )

    normalized = normalize_label_frame(labels, dataset_name="TEST")

    assert normalized[GROUP_LABEL_COLUMN].iloc[[0, 1, 3, 4, 5]].tolist() == [
        "ASD",
        "MDD",
        "SAD",
        "ADHD",
        "HG",
    ]
    assert pd.isna(normalized[GROUP_LABEL_COLUMN].iloc[2])


def test_normalize_label_frame_falls_back_to_explicit_multiclass_column():
    labels = pd.DataFrame(
        {
            "id": ["P1", "P2"],
            "SITCondition.MULT": ["asd", "con"],
        }
    )

    normalized = normalize_label_frame(labels, dataset_name="TEST")

    assert normalized[GROUP_LABEL_COLUMN].tolist() == ["ASD", "CON"]


def test_normalize_label_frame_prefers_clear_conditions_over_multiclass_column():
    labels = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "SITCondition.ASD": [1, 0, 1],
            "SITCondition.MDD": [0, 0, 1],
            "SITCondition.HG": [0, 1, 0],
            "SITCondition.MULT": ["int", "con", "mix"],
        }
    )

    normalized = normalize_label_frame(labels, dataset_name="TEST")

    assert normalized[GROUP_LABEL_COLUMN].iloc[:2].tolist() == ["ASD", "HG"]
    assert pd.isna(normalized[GROUP_LABEL_COLUMN].iloc[2])


def test_filter_by_group_uses_clear_condition_membership():
    labels = _labels_frame()
    values = pd.DataFrame(
        {
            "id": ["ASD1", "MDD1", "COM1", "HG1"],
            "dataset": ["TEST", "TEST", "TEST", "TEST"],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )

    asd = filter_by_group(values, labels, "ASD")
    mdd = filter_by_group(values, labels, "MDD")
    hg = filter_by_group(values, labels, "HG")

    assert asd["id"].tolist() == ["ASD1"]
    assert mdd["id"].tolist() == ["MDD1"]
    assert hg["id"].tolist() == ["HG1"]


def test_compute_gaze_color_bounds_uses_nonzero_histogram_percentiles():
    gaze = pd.DataFrame(
        {
            "gaze_angle_x": [-0.2, 0.0, 0.0, 0.2, 0.2, 0.2],
            "gaze_angle_y": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )

    bounds = compute_gaze_color_bounds([gaze])

    assert np.allclose(bounds, np.percentile(np.array([1.0, 2.0, 3.0]), [0, 20, 40, 60, 80, 99]))


def test_get_available_groups_returns_only_clear_condition_groups():
    labels = _labels_frame()

    assert get_available_groups(labels) == ["ASD", "MDD", "SAD", "ADHD", "HG"]


def test_restrict_to_condition_groups_reassigns_clear_groups_and_excludes_comorbid():
    labels = _labels_frame()
    values = labels[["id", "group", "SITCondition.ASD", "SITCondition.MDD", "SITCondition.HG"]].copy()

    restricted = restrict_to_condition_groups(values, group_names=["ASD", "MDD", "HG"])

    assert restricted["id"].tolist() == ["ASD1", "MDD1", "HG1"]
    assert restricted["group"].tolist() == ["ASD", "MDD", "HG"]


def test_resolve_mimicry_features_uses_three_au_sets_and_two_methods():
    frame = pd.DataFrame(
        columns=[
            "mimicry_smile_max_corr_mean",
            "mimicry_smile_max_cosine",
            "mimicry_frown_disgust_max_corr_mean",
            "mimicry_frown_disgust_max_cosine",
            "mimicry_all_detected_max_corr_mean",
            "mimicry_all_detected_max_cosine",
            "mimicry_smile_mean_cosine",
        ]
    )

    features = resolve_mimicry_features(frame, requested_features=())

    assert features == [
        "mimicry_smile_max_corr_mean",
        "mimicry_smile_max_cosine",
        "mimicry_frown_disgust_max_corr_mean",
        "mimicry_frown_disgust_max_cosine",
        "mimicry_all_detected_max_corr_mean",
        "mimicry_all_detected_max_cosine",
    ]
    assert label_mimicry_feature("mimicry_all_detected_max_cosine") == (
        "Best expression similarity (all AUs)"
    )


def test_prepare_mimicry_long_uses_clear_groups_and_readable_feature_labels():
    labels = _labels_frame()
    mimicry_features = pd.DataFrame(
        {
            "id": ["ASD1", "MDD1", "COM1", "HG1"],
            "dataset": ["TEST", "TEST", "TEST", "TEST"],
            "mimicry_smile_max_corr_mean": [0.6, 0.4, 0.9, 0.8],
            "mimicry_smile_max_cosine": [0.7, 0.5, 0.95, 0.85],
            "mimicry_frown_disgust_max_corr_mean": [0.1, 0.2, 0.3, 0.4],
            "mimicry_frown_disgust_max_cosine": [0.2, 0.3, 0.4, 0.5],
            "mimicry_all_selected_max_corr_mean": [0.5, 0.4, 0.3, 0.2],
            "mimicry_all_selected_max_cosine": [0.55, 0.45, 0.35, 0.25],
        }
    )
    bundle = VisualizationDataBundle(labels=labels, mimicry_features=mimicry_features)

    long_df, features = prepare_mimicry_long(bundle, requested_features=())

    assert "COM1" not in long_df["id"].tolist()
    assert set(long_df["group"]) == {"ASD", "MDD", "HG"}
    assert len(features) == 6
    assert set(long_df["feature_label"]) == {
        "Best correlation (smile)",
        "Best expression similarity (smile)",
        "Best correlation (frown/disgust)",
        "Best expression similarity (frown/disgust)",
        "Best correlation (all AUs)",
        "Best expression similarity (all AUs)",
    }


def test_prepare_voice_long_uses_clear_condition_groups():
    labels = _labels_frame()
    voice_features = pd.DataFrame(
        {
            "id": ["ASD1", "COM1", "HG1"],
            "dataset": ["TEST", "TEST", "TEST"],
            "audio_loudness_sma3_amean_neutral": [1.0, 2.0, 3.0],
        }
    )
    bundle = VisualizationDataBundle(labels=labels, voice_features=voice_features)

    long_df = prepare_voice_long(bundle)

    assert long_df["id"].tolist() == ["ASD1", "HG1"]
    assert long_df["group"].tolist() == ["ASD", "HG"]
    assert long_df["feature"].tolist() == ["loudness_sma3_amean", "loudness_sma3_amean"]
    assert long_df["phase"].tolist() == ["neutral", "neutral"]


def test_prepare_head_long_uses_clear_condition_groups():
    labels = _labels_frame()
    head_features = pd.DataFrame(
        {
            "id": ["ASD1", "COM1", "HG1"],
            "dataset": ["TEST", "TEST", "TEST"],
            "head_pose_Rx_mean": [0.1, 0.2, 0.3],
        }
    )
    bundle = VisualizationDataBundle(labels=labels, head_features=head_features)

    long_df, features = prepare_head_long(bundle, requested_features=("head_pose_Rx_mean",))

    assert features == ["head_pose_Rx_mean"]
    assert long_df["id"].tolist() == ["ASD1", "HG1"]
    assert long_df["group"].tolist() == ["ASD", "HG"]
