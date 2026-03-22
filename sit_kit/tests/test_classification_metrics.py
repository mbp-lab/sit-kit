import numpy as np
import pandas as pd

from sit_kit.classification.metrics import (
    compute_threshold_diagnostics,
    evaluate_clean_controls,
    evaluate_multiclass_predictions,
    evaluate_multilabel_predictions,
    evaluate_subgroups_from_oof,
)


def test_evaluate_multilabel_predictions_returns_nan_for_one_class_metrics():
    frame = pd.DataFrame(
        {
            "ASD_true": [0, 0],
            "ASD_pred": [0, 1],
            "ASD_prob": [0.1, 0.8],
        }
    )

    metrics = evaluate_multilabel_predictions(frame, target_labels=("ASD",))
    asd_row = metrics.loc[metrics["row_type"] == "label"].iloc[0]
    overall_row = metrics.loc[metrics["row_type"] == "aggregate"].iloc[0]

    assert np.isnan(asd_row["auroc"])
    assert np.isnan(asd_row["auprc"])
    assert np.isnan(asd_row["balanced_accuracy"])
    assert asd_row["accuracy"] == 0.5
    assert asd_row["specificity"] == 0.5
    assert np.isnan(overall_row["macro_f1"])
    assert overall_row["micro_f1"] == 0.0


def test_evaluate_subgroups_from_oof_reports_expected_group_sizes():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4"],
            "OTHER": [0, 0, 1, 0],
            "ASD_true": [0, 1, 1, 0],
            "ADHD_true": [0, 0, 1, 0],
            "MDD_true": [0, 0, 0, 1],
            "SAD_true": [0, 0, 0, 0],
            "ASD_pred": [0, 1, 0, 0],
            "ADHD_pred": [0, 0, 1, 0],
            "MDD_pred": [0, 0, 0, 1],
            "SAD_pred": [0, 0, 0, 0],
            "ASD_prob": [0.1, 0.9, 0.4, 0.2],
            "ADHD_prob": [0.1, 0.1, 0.8, 0.2],
            "MDD_prob": [0.1, 0.2, 0.3, 0.9],
            "SAD_prob": [0.1, 0.1, 0.2, 0.1],
        }
    )

    subgroup_metrics = evaluate_subgroups_from_oof(frame)
    aggregate_rows = subgroup_metrics.loc[subgroup_metrics["row_type"] == "aggregate"]
    counts = dict(zip(aggregate_rows["subgroup"], aggregate_rows["n_samples"], strict=False))

    assert counts["full_sample"] == 4
    assert counts["clean_control"] == 1
    assert counts["clear_case"] == 2
    assert counts["comorbid_case"] == 1
    assert counts["other_present"] == 1


def test_evaluate_clean_controls_derives_control_metrics_from_oof_predictions():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "OTHER": [0, 0, 1],
            "ASD_true": [0, 1, 0],
            "ADHD_true": [0, 0, 0],
            "MDD_true": [0, 0, 0],
            "SAD_true": [0, 0, 0],
            "ASD_pred": [0, 1, 1],
            "ADHD_pred": [0, 0, 0],
            "MDD_pred": [0, 0, 0],
            "SAD_pred": [0, 0, 0],
            "ASD_prob": [0.1, 0.8, 0.9],
            "ADHD_prob": [0.1, 0.1, 0.1],
            "MDD_prob": [0.1, 0.1, 0.1],
            "SAD_prob": [0.1, 0.1, 0.1],
        }
    )

    control_metrics = evaluate_clean_controls(frame)
    row = control_metrics.iloc[0]

    assert row["label"] == "CLEAN_CONTROL"
    assert row["support_positive"] == 1
    assert row["predicted_positive"] == 1
    assert row["accuracy"] == 1.0
    assert row["f1"] == 1.0


def test_compute_threshold_diagnostics_returns_all_requested_thresholds():
    frame = pd.DataFrame(
        {
            "ASD_true": [0, 1, 1],
            "ASD_pred": [0, 1, 0],
            "ASD_prob": [0.2, 0.7, 0.6],
        }
    )

    diagnostics = compute_threshold_diagnostics(
        frame,
        target_labels=("ASD",),
        thresholds=(0.3, 0.5, 0.7),
    )

    assert diagnostics["threshold"].tolist() == [0.3, 0.5, 0.7]
    assert diagnostics["row_type"].tolist() == ["threshold", "threshold", "threshold"]
    assert diagnostics["label"].tolist() == ["ASD", "ASD", "ASD"]


def test_evaluate_multiclass_predictions_returns_metrics_and_confusion_matrix():
    frame = pd.DataFrame(
        {
            "multiclass_target": ["ASD", "ADHD", "MDD", "SAD", "CON"],
            "multiclass_pred": ["ASD", "ADHD", "CON", "SAD", "CON"],
            "multiclass_prob_ASD": [0.8, 0.1, 0.1, 0.1, 0.1],
            "multiclass_prob_ADHD": [0.05, 0.7, 0.1, 0.1, 0.1],
            "multiclass_prob_MDD": [0.05, 0.1, 0.3, 0.1, 0.1],
            "multiclass_prob_SAD": [0.05, 0.05, 0.1, 0.7, 0.1],
            "multiclass_prob_CON": [0.05, 0.05, 0.4, 0.0, 0.6],
        }
    )

    evaluation = evaluate_multiclass_predictions(frame)

    assert evaluation.metrics.shape[0] == 6
    overall_row = evaluation.metrics.loc[evaluation.metrics["row_type"] == "overall"].iloc[0]
    assert overall_row["overall_accuracy"] == 0.8
    assert not np.isnan(overall_row["macro_f1"])

    assert list(evaluation.confusion_matrix.columns) == [
        "true_label",
        "pred_ASD",
        "pred_ADHD",
        "pred_MDD",
        "pred_SAD",
        "pred_CON",
    ]
    assert evaluation.confusion_matrix.shape == (5, 6)
