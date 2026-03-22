import pandas as pd

from sit_kit.classification.xgb_loocv import run_multilabel_loocv


def test_run_multilabel_loocv_uses_constant_fallback_for_one_class_label():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "OTHER": [0, 0, 0],
            "feature_a": [0.1, 0.2, 0.3],
            "feature_b": [1.0, 1.5, 2.0],
            "ASD": [0, 0, 0],
        }
    )

    result = run_multilabel_loocv(
        frame,
        feature_cols=("feature_a", "feature_b"),
        target_labels=("ASD",),
        show_progress=False,
    )

    oof = result.oof_predictions
    assert oof["training_regime"].tolist() == ["full", "full", "full"]
    assert oof["ASD_used_fallback"].tolist() == [True, True, True]
    assert oof["ASD_prob"].tolist() == [0.0, 0.0, 0.0]
    assert oof["ASD_pred"].tolist() == [0, 0, 0]
    assert oof["ASD_true"].tolist() == [0, 0, 0]


def test_run_multilabel_loocv_clear_regime_records_training_counts():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "OTHER": [0, 0, 0],
            "feature_a": [0.1, 0.2, 0.3],
            "feature_b": [1.0, 1.5, 2.0],
            "ASD": [0, 0, 0],
        }
    )

    result = run_multilabel_loocv(
        frame,
        feature_cols=("feature_a", "feature_b"),
        target_labels=("ASD",),
        training_regime="clear",
        show_progress=False,
    )

    oof = result.oof_predictions
    assert oof["training_regime"].tolist() == ["clear", "clear", "clear"]
    assert oof["train_sample_count_removed"].tolist() == [0, 0, 0]
