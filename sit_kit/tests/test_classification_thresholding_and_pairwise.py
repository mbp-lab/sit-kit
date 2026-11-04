import pandas as pd

from sit_kit.classification.pairwise import build_pairwise_subset
from sit_kit.classification.thresholding import select_optimal_threshold


def test_select_optimal_threshold_f1_prefers_best_cutoff():
    result = select_optimal_threshold(
        y_true=[1, 1, 0, 0],
        y_prob=[0.90, 0.60, 0.55, 0.10],
        thresholds=[0.50, 0.70],
        objective="f1",
    )

    assert result.threshold == 0.50
    assert result.feasible is True
    assert result.selection_reason == "optimized_threshold"


def test_select_optimal_threshold_respects_min_specificity_constraint():
    result = select_optimal_threshold(
        y_true=[1, 1, 0, 0],
        y_prob=[0.95, 0.65, 0.60, 0.10],
        thresholds=[0.50, 0.70],
        objective="recall_at_min_specificity",
        min_specificity=0.80,
    )

    assert result.threshold == 0.70
    assert result.feasible is True
    assert result.specificity >= 0.80


def test_build_pairwise_subset_clean_keeps_only_clear_single_diagnosis_profiles():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4", "P5"],
            "ASD": [1, 0, 1, 0, 1],
            "ADHD": [0, 1, 1, 0, 0],
            "MDD": [0, 0, 0, 0, 0],
            "SAD": [0, 0, 0, 0, 0],
            "OTHER": [0, 0, 0, 0, 1],
        }
    )

    subset, positive_label, negative_label = build_pairwise_subset(
        frame,
        comparison_label="ADHD",
        analysis_mode="clean",
    )

    assert positive_label == "ASD"
    assert negative_label == "ADHD"
    assert subset["id"].tolist() == ["P1", "P2"]
    assert subset["pairwise_target"].tolist() == [1, 0]


def test_build_pairwise_subset_realistic_excludes_ambiguous_overlap_but_keeps_other_comorbidity():
    frame = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3", "P4", "P5"],
            "ASD": [1, 0, 1, 1, 0],
            "ADHD": [0, 1, 1, 0, 1],
            "MDD": [0, 0, 0, 1, 0],
            "SAD": [0, 0, 0, 0, 1],
            "OTHER": [0, 0, 0, 0, 0],
        }
    )

    subset, _, _ = build_pairwise_subset(
        frame,
        comparison_label="ADHD",
        analysis_mode="realistic",
    )

    assert subset["id"].tolist() == ["P1", "P2", "P4", "P5"]
    assert subset["pairwise_target"].tolist() == [1, 0, 1, 0]
