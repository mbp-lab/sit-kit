import numpy as np
import pandas as pd

from sit_kit.classification.paper_analysis import (
    bootstrap_confidence_intervals,
    compute_asd_error_analysis,
    compute_asd_threshold_analysis,
)


def _example_multilabel_oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "gender": ["female", "male", "female", "male", "female", "diverse"],
            "OTHER": [0, 0, 1, 0, 0, 0],
            "ASD_true": [1, 0, 1, 0, 0, 1],
            "ADHD_true": [0, 1, 1, 0, 0, 0],
            "MDD_true": [0, 0, 0, 1, 0, 0],
            "SAD_true": [0, 0, 0, 0, 1, 0],
            "ASD_pred": [1, 0, 1, 1, 0, 0],
            "ADHD_pred": [0, 1, 1, 0, 0, 0],
            "MDD_pred": [0, 0, 0, 1, 0, 0],
            "SAD_pred": [0, 0, 0, 0, 1, 0],
            "ASD_prob": [0.9, 0.2, 0.8, 0.7, 0.3, 0.4],
            "ADHD_prob": [0.1, 0.8, 0.7, 0.2, 0.1, 0.2],
            "MDD_prob": [0.1, 0.1, 0.2, 0.8, 0.1, 0.1],
            "SAD_prob": [0.1, 0.1, 0.2, 0.1, 0.9, 0.1],
        }
    )


def test_bootstrap_confidence_intervals_returns_expected_tables():
    frame = _example_multilabel_oof()

    tables = bootstrap_confidence_intervals(
        {"full": frame},
        target_labels=("ASD", "ADHD", "MDD", "SAD"),
        n_resamples=10,
        random_state=0,
    )

    assert set(tables) == {
        "bootstrap_ci_overall",
        "bootstrap_ci_asd",
        "bootstrap_ci_subgroups",
    }
    assert set(tables["bootstrap_ci_overall"]["metric"]) == {
        "macro_auroc",
        "macro_auprc",
        "macro_f1",
        "micro_f1",
    }
    assert set(tables["bootstrap_ci_asd"]["metric"]) == {"ASD_auroc", "ASD_auprc", "ASD_f1"}
    assert "clear_case" in set(tables["bootstrap_ci_subgroups"]["subgroup"])


def test_compute_asd_threshold_analysis_returns_requested_thresholds_and_operating_points():
    frame = _example_multilabel_oof()

    analysis_df, operating_points_df = compute_asd_threshold_analysis(
        frame,
        thresholds=(0.25, 0.5, 0.75),
    )

    full_thresholds = analysis_df.loc[analysis_df["subgroup"] == "full_sample", "threshold"].tolist()
    assert full_thresholds == [0.25, 0.5, 0.75]
    assert {
        "threshold_0.50",
        "best_f1",
        "recall_ge_0.80",
        "recall_ge_0.90",
    }.issubset(set(operating_points_df["operating_point"]))
    assert np.isfinite(analysis_df.loc[analysis_df["subgroup"] == "clean_control", "clean_control_flag_rate"]).all()


def test_compute_asd_error_analysis_groups_by_composition_and_gender():
    frame = _example_multilabel_oof()

    error_df = compute_asd_error_analysis(frame)

    assert set(error_df["error_type"]) == {"false_positive", "false_negative"}
    assert "diagnosis_composition" in set(error_df["analysis_type"])
    assert "gender" in set(error_df["analysis_type"])
    fp_gender = error_df.loc[
        (error_df["analysis_type"] == "gender") & (error_df["error_type"] == "false_positive")
    ]
    assert not fp_gender.empty
