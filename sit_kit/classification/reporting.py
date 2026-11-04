from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from sit_kit.classification.data import DEFAULT_OTHER_LABEL, DEFAULT_TARGET_LABELS
from sit_kit.classification.metrics import (
    compute_threshold_diagnostics,
    evaluate_clean_controls,
    evaluate_multiclass_predictions,
    evaluate_multilabel_predictions,
    evaluate_subgroups_from_oof,
)
from sit_kit.classification.paper_analysis import AblationExperimentResult
from sit_kit.classification.plots import (
    plot_ablation_overall_metrics,
    plot_ablation_per_label_auprc,
    plot_asd_ablation_metrics,
    plot_calibration_curves,
    plot_multiclass_class_distribution,
    plot_multiclass_confusion_matrices,
    plot_multiclass_ovr_roc_pr,
    plot_multilabel_metric_bars,
    plot_multilabel_roc_pr,
    plot_multilabel_threshold_curves,
    plot_probability_distributions,
    plot_regime_comparison_summary,
    plot_regime_per_label_comparison,
)
from sit_kit.visualizations.common import save_dataframe


@dataclass(frozen=True)
class PaperOutputPaths:
    """Filesystem layout for paper-ready exports."""

    root: Path
    tables_dir: Path
    figures_dir: Path
    report_path: Path


@dataclass(frozen=True)
class PaperExportResult:
    """Summary of generated paper tables, figures, and markdown report."""

    tables: dict[str, Path]
    figures: dict[str, Path]
    report_path: Path


def build_paper_output_paths(root: Path) -> PaperOutputPaths:
    """Create and return the paper output directory layout."""

    tables_dir = root / "tables"
    figures_dir = root / "figures"
    report_path = root / "report_summary.md"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return PaperOutputPaths(
        root=root,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        report_path=report_path,
    )


def create_multilabel_paper_tables(
    oof_df: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    thresholds: Optional[Sequence[float]] = None,
    exclude_other_from_comorbid: bool = False,
) -> dict[str, pd.DataFrame]:
    """Create paper-ready multilabel tables from saved OOF predictions."""

    full_metrics = evaluate_multilabel_predictions(
        oof_df,
        target_labels=target_labels,
    )
    subgroup_metrics = evaluate_subgroups_from_oof(
        oof_df,
        target_labels=target_labels,
        other_label=other_label,
        exclude_other_from_comorbid=exclude_other_from_comorbid,
    )
    control_metrics = evaluate_clean_controls(
        oof_df,
        target_labels=target_labels,
        other_label=other_label,
    )
    threshold_diagnostics = compute_threshold_diagnostics(
        oof_df,
        target_labels=target_labels,
        thresholds=thresholds,
    )

    return {
        "multilabel_per_label_metrics": full_metrics.loc[full_metrics["row_type"] == "label"].reset_index(drop=True),
        "multilabel_aggregate_metrics": full_metrics.loc[full_metrics["row_type"] == "aggregate"].reset_index(drop=True),
        "multilabel_subgroup_metrics": subgroup_metrics.reset_index(drop=True),
        "multilabel_clean_control_metrics": control_metrics.reset_index(drop=True),
        "multilabel_threshold_diagnostics": threshold_diagnostics.reset_index(drop=True),
        "sample_sizes_and_prevalence": summarize_multilabel_sample_sizes(
            oof_df,
            target_labels=target_labels,
            other_label=other_label,
        ),
    }


def create_multiclass_paper_tables(
    oof_df: pd.DataFrame,
    *,
    class_labels: Sequence[str],
    target_col: str = "multiclass_target",
) -> dict[str, pd.DataFrame]:
    """Create paper-ready clean multiclass tables from saved OOF predictions."""

    evaluation = evaluate_multiclass_predictions(
        oof_df,
        class_labels=class_labels,
        target_col=target_col,
    )
    return {
        "multiclass_overall_metrics": evaluation.metrics.loc[
            evaluation.metrics["row_type"] == "overall"
        ].reset_index(drop=True),
        "multiclass_per_class_metrics": evaluation.metrics.loc[
            evaluation.metrics["row_type"] == "class"
        ].reset_index(drop=True),
        "multiclass_confusion_matrix": evaluation.confusion_matrix.reset_index(drop=True),
    }


def compare_training_regimes(
    fulltrain_oof: pd.DataFrame,
    cleartrain_oof: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    exclude_other_from_comorbid: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build summary and per-label comparison tables for full vs clear training."""

    regime_frames = {
        "full": fulltrain_oof.copy(),
        "clear": cleartrain_oof.copy(),
    }

    summary_rows: list[pd.DataFrame] = []
    per_label_rows: list[pd.DataFrame] = []
    control_rows: list[pd.DataFrame] = []
    for regime_name, oof_df in regime_frames.items():
        subgroup_metrics = evaluate_subgroups_from_oof(
            oof_df,
            target_labels=target_labels,
            other_label=other_label,
            exclude_other_from_comorbid=exclude_other_from_comorbid,
        )
        summary = subgroup_metrics.loc[subgroup_metrics["row_type"] == "aggregate", [
            "subgroup",
            "macro_f1",
            "micro_f1",
            "macro_auprc",
            "macro_auroc",
            "subset_accuracy",
            "hamming_loss",
            "label_ranking_loss",
            "coverage_error",
            "n_samples",
        ]].copy()
        summary.insert(0, "training_regime", regime_name)
        summary_rows.append(summary)

        per_label = evaluate_multilabel_predictions(
            oof_df,
            target_labels=target_labels,
        ).loc[lambda df: df["row_type"] == "label", [
            "label",
            "prevalence",
            "support_positive",
            "support_negative",
            "auroc",
            "auprc",
            "precision",
            "recall",
            "specificity",
            "npv",
            "f1",
        ]].copy()
        per_label.insert(0, "training_regime", regime_name)
        per_label_rows.append(per_label)

        control_df = evaluate_clean_controls(
            oof_df,
            target_labels=target_labels,
            other_label=other_label,
        ).copy()
        control_df.insert(0, "training_regime", regime_name)
        control_rows.append(control_df)

    return {
        "regime_comparison_summary": pd.concat(summary_rows, ignore_index=True),
        "regime_comparison_per_label": pd.concat(per_label_rows, ignore_index=True),
        "regime_comparison_controls": pd.concat(control_rows, ignore_index=True),
    }


def export_paper_report(
    *,
    multilabel_oof: pd.DataFrame,
    clean_multiclass_oof: pd.DataFrame,
    paper_output_root: Path,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    class_labels: Sequence[str],
    other_label: str = DEFAULT_OTHER_LABEL,
    thresholds: Optional[Sequence[float]] = None,
    fulltrain_oof: Optional[pd.DataFrame] = None,
    cleartrain_oof: Optional[pd.DataFrame] = None,
    exclude_other_from_comorbid: bool = False,
    ablation_result: Optional[AblationExperimentResult] = None,
    bootstrap_tables: Optional[dict[str, pd.DataFrame]] = None,
    asd_threshold_analysis: Optional[pd.DataFrame] = None,
    asd_threshold_operating_points: Optional[pd.DataFrame] = None,
    asd_error_analysis: Optional[pd.DataFrame] = None,
    nested_tables: Optional[dict[str, pd.DataFrame]] = None,
    pairwise_tables: Optional[dict[str, pd.DataFrame]] = None,
    lodo_tables: Optional[dict[str, pd.DataFrame]] = None,
) -> PaperExportResult:
    """Export paper-ready tables, figures, and a concise markdown summary."""

    output_paths = build_paper_output_paths(paper_output_root)
    tables: dict[str, Path] = {}
    figures: dict[str, Path] = {}

    multilabel_tables = create_multilabel_paper_tables(
        multilabel_oof,
        target_labels=target_labels,
        other_label=other_label,
        thresholds=thresholds,
        exclude_other_from_comorbid=exclude_other_from_comorbid,
    )
    multiclass_tables = create_multiclass_paper_tables(
        clean_multiclass_oof,
        class_labels=class_labels,
    )
    regime_tables: dict[str, pd.DataFrame] = {}
    ablation_tables: dict[str, pd.DataFrame] = {}
    if fulltrain_oof is not None and cleartrain_oof is not None:
        regime_tables = compare_training_regimes(
            fulltrain_oof,
            cleartrain_oof,
            target_labels=target_labels,
            other_label=other_label,
            exclude_other_from_comorbid=exclude_other_from_comorbid,
        )
    if ablation_result is not None:
        ablation_tables = {
            "ablation_summary_overall": ablation_result.overall_metrics.reset_index(drop=True),
            "ablation_summary_per_label": ablation_result.per_label_metrics.reset_index(drop=True),
            "ablation_summary_subgroups": ablation_result.subgroup_metrics.reset_index(drop=True),
            "ablation_summary_controls": ablation_result.control_metrics.reset_index(drop=True),
            "ablation_feature_counts": ablation_result.ablation_feature_counts.reset_index(drop=True),
        }

    table_bundles = {
        **multilabel_tables,
        **multiclass_tables,
        **regime_tables,
        **ablation_tables,
    }
    if bootstrap_tables:
        table_bundles.update(bootstrap_tables)
    if asd_threshold_analysis is not None:
        table_bundles["multilabel_threshold_analysis"] = asd_threshold_analysis.reset_index(drop=True)
    if asd_threshold_operating_points is not None:
        table_bundles["multilabel_threshold_operating_points"] = asd_threshold_operating_points.reset_index(drop=True)
    if asd_error_analysis is not None:
        table_bundles["asd_error_analysis"] = asd_error_analysis.reset_index(drop=True)
    if nested_tables:
        table_bundles.update(nested_tables)
    if pairwise_tables:
        table_bundles.update(pairwise_tables)
    if lodo_tables:
        table_bundles.update(lodo_tables)

    for ablation_name, oof_df in (ablation_result.oof_by_ablation.items() if ablation_result is not None else []):
        table_bundles[f"ablation_oof_{ablation_name}"] = oof_df.reset_index(drop=True)

    for stem, frame in table_bundles.items():
        path = output_paths.tables_dir / f"{stem}.csv"
        save_dataframe(frame, path)
        tables[stem] = path

    figures.update(plot_multilabel_roc_pr(
        multilabel_oof,
        figures_dir=output_paths.figures_dir,
        target_labels=target_labels,
    ))
    figures["multilabel_probability_histograms"] = plot_probability_distributions(
        multilabel_oof,
        figures_dir=output_paths.figures_dir,
        target_labels=target_labels,
    )
    figures["multilabel_calibration_curves"] = plot_calibration_curves(
        multilabel_oof,
        figures_dir=output_paths.figures_dir,
        target_labels=target_labels,
    )
    figures.update(plot_multilabel_metric_bars(
        multilabel_tables["multilabel_per_label_metrics"],
        figures_dir=output_paths.figures_dir,
    ))

    figures.update(plot_multiclass_confusion_matrices(
        multiclass_tables["multiclass_confusion_matrix"],
        figures_dir=output_paths.figures_dir,
    ))
    figures.update(plot_multiclass_ovr_roc_pr(
        clean_multiclass_oof,
        figures_dir=output_paths.figures_dir,
        class_labels=class_labels,
    ))
    figures["multiclass_class_distribution"] = plot_multiclass_class_distribution(
        clean_multiclass_oof,
        figures_dir=output_paths.figures_dir,
    )

    if regime_tables:
        figures["regime_comparison_summary"] = plot_regime_comparison_summary(
            regime_tables["regime_comparison_summary"],
            figures_dir=output_paths.figures_dir,
        )
        figures["regime_comparison_per_label"] = plot_regime_per_label_comparison(
            regime_tables["regime_comparison_per_label"],
            figures_dir=output_paths.figures_dir,
        )
    if ablation_result is not None and not ablation_result.overall_metrics.empty:
        figures["ablation_overall_metrics"] = plot_ablation_overall_metrics(
            ablation_result.overall_metrics,
            figures_dir=output_paths.figures_dir,
        )
    if ablation_result is not None and not ablation_result.per_label_metrics.empty:
        figures["ablation_per_label_auprc"] = plot_ablation_per_label_auprc(
            ablation_result.per_label_metrics,
            figures_dir=output_paths.figures_dir,
        )
        figures["ablation_asd_metrics"] = plot_asd_ablation_metrics(
            ablation_result.per_label_metrics,
            figures_dir=output_paths.figures_dir,
        )
    if asd_threshold_analysis is not None and asd_threshold_operating_points is not None:
        figures.update(
            plot_multilabel_threshold_curves(
                asd_threshold_analysis,
                operating_points=asd_threshold_operating_points,
                figures_dir=output_paths.figures_dir,
            )
        )

    markdown = build_paper_report_markdown(
        multilabel_oof=multilabel_oof,
        multilabel_tables=multilabel_tables,
        clean_multiclass_oof=clean_multiclass_oof,
        multiclass_tables=multiclass_tables,
        regime_tables=regime_tables,
        ablation_tables=ablation_tables,
        bootstrap_tables=bootstrap_tables or {},
        asd_threshold_analysis=asd_threshold_analysis,
        asd_threshold_operating_points=asd_threshold_operating_points,
        asd_error_analysis=asd_error_analysis,
        nested_tables=nested_tables or {},
        pairwise_tables=pairwise_tables or {},
        lodo_tables=lodo_tables or {},
        report_path=output_paths.report_path,
        table_paths=tables,
        figure_paths=figures,
        target_labels=target_labels,
        other_label=other_label,
    )
    output_paths.report_path.write_text(markdown, encoding="utf-8")

    return PaperExportResult(
        tables=tables,
        figures=figures,
        report_path=output_paths.report_path,
    )


def summarize_multilabel_sample_sizes(
    oof_df: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
) -> pd.DataFrame:
    """Create a compact sample-size and prevalence summary table."""

    rows: list[dict[str, Any]] = [
        {"category": "participants_total", "value": int(len(oof_df))},
    ]
    for helper_column in [
        "is_clean_control",
        "is_clear_case",
        "is_comorbid_case",
        "is_other_present",
    ]:
        if helper_column in oof_df.columns:
            rows.append({"category": helper_column, "value": int(oof_df[helper_column].sum())})
    for label in target_labels:
        true_column = f"{label}_true" if f"{label}_true" in oof_df.columns else label
        rows.append({
            "category": f"{label}_prevalence",
            "value": float(oof_df[true_column].mean()) if len(oof_df) > 0 else np.nan,
        })
        rows.append({
            "category": f"{label}_support",
            "value": int(oof_df[true_column].sum()) if len(oof_df) > 0 else 0,
        })
    if other_label in oof_df.columns:
        rows.append({
            "category": f"{other_label}_support",
            "value": int(oof_df[other_label].sum()),
        })
    elif f"{other_label}_true" in oof_df.columns:
        rows.append({
            "category": f"{other_label}_support",
            "value": int(oof_df[f"{other_label}_true"].sum()),
        })
    return pd.DataFrame(rows)


def build_paper_report_markdown(
    *,
    multilabel_oof: pd.DataFrame,
    multilabel_tables: dict[str, pd.DataFrame],
    clean_multiclass_oof: pd.DataFrame,
    multiclass_tables: dict[str, pd.DataFrame],
    regime_tables: dict[str, pd.DataFrame],
    ablation_tables: dict[str, pd.DataFrame],
    bootstrap_tables: dict[str, pd.DataFrame],
    asd_threshold_analysis: Optional[pd.DataFrame],
    asd_threshold_operating_points: Optional[pd.DataFrame],
    asd_error_analysis: Optional[pd.DataFrame],
    nested_tables: dict[str, pd.DataFrame],
    pairwise_tables: dict[str, pd.DataFrame],
    lodo_tables: dict[str, pd.DataFrame],
    report_path: Path,
    table_paths: dict[str, Path],
    figure_paths: dict[str, Path],
    target_labels: Sequence[str],
    other_label: str,
) -> str:
    """Build a concise markdown summary for paper-ready exports."""

    per_label = multilabel_tables["multilabel_per_label_metrics"]
    aggregate = multilabel_tables["multilabel_aggregate_metrics"].iloc[0]
    subgroup_aggregate = multilabel_tables["multilabel_subgroup_metrics"].loc[
        lambda df: df["row_type"] == "aggregate"
    ].reset_index(drop=True)
    control_metrics = multilabel_tables["multilabel_clean_control_metrics"].iloc[0]
    multiclass_overall = multiclass_tables["multiclass_overall_metrics"].iloc[0]
    ablation_overall = ablation_tables.get("ablation_summary_overall", pd.DataFrame())
    ablation_per_label = ablation_tables.get("ablation_summary_per_label", pd.DataFrame())
    nested_metrics = nested_tables.get("nested_multilabel_metrics", pd.DataFrame())
    nested_threshold_summary = nested_tables.get("nested_multilabel_threshold_summary", pd.DataFrame())
    pairwise_metrics = pairwise_tables.get("pairwise_binary_metrics", pd.DataFrame())
    lodo_pooled_metrics = lodo_tables.get("multilabel_lodo_pooled_metrics", pd.DataFrame())
    lodo_per_dataset_metrics = lodo_tables.get("multilabel_lodo_per_dataset_metrics", pd.DataFrame())

    lines = [
        "# ACMMM26 Paper Report",
        "",
        "## Sample Sizes",
        f"- Total participants: {len(multilabel_oof)}",
        f"- Clean controls: {_sum_helper(multilabel_oof, 'is_clean_control')}",
        f"- Clear cases: {_sum_helper(multilabel_oof, 'is_clear_case')}",
        f"- Comorbid cases: {_sum_helper(multilabel_oof, 'is_comorbid_case')}",
        f"- OTHER present: {_sum_helper(multilabel_oof, 'is_other_present')}",
        f"- Clean multiclass subset: {len(clean_multiclass_oof)}",
        "",
        "## Label Prevalences",
    ]
    for _, row in per_label.iterrows():
        lines.append(
            f"- {row['label']}: prevalence={_fmt(row['prevalence'])}, "
            f"support={int(row['support_positive'])}"
        )

    lines.extend([
        "",
        "## Overall Multilabel Results",
        f"- Macro AUROC: {_fmt(aggregate['macro_auroc'])}",
        f"- Macro AUPRC: {_fmt(aggregate['macro_auprc'])}",
        f"- Macro F1: {_fmt(aggregate['macro_f1'])}",
        f"- Micro F1: {_fmt(aggregate['micro_f1'])}",
        f"- Hamming loss: {_fmt(aggregate['hamming_loss'])}",
        f"- Subset accuracy: {_fmt(aggregate['subset_accuracy'])}",
        f"- Label ranking loss: {_fmt(aggregate['label_ranking_loss'])}",
        f"- Coverage error: {_fmt(aggregate['coverage_error'])}",
        "",
        "## Subgroup Results",
    ])
    for _, row in subgroup_aggregate.iterrows():
        lines.append(
            f"- {row['subgroup']}: macro_f1={_fmt(row['macro_f1'])}, "
            f"micro_f1={_fmt(row['micro_f1'])}, macro_auprc={_fmt(row['macro_auprc'])}, "
            f"macro_auroc={_fmt(row['macro_auroc'])}"
        )

    lines.extend([
        "",
        "## Control-Group Results",
        f"- Clean control AUROC: {_fmt(control_metrics['auroc'])}",
        f"- Clean control AUPRC: {_fmt(control_metrics['auprc'])}",
        f"- Clean control F1: {_fmt(control_metrics['f1'])}",
        f"- Clean control NPV: {_fmt(control_metrics['npv'])}",
        "",
        "## Clean Multiclass Results",
        f"- Accuracy: {_fmt(multiclass_overall['overall_accuracy'])}",
        f"- Balanced accuracy: {_fmt(multiclass_overall['balanced_accuracy'])}",
        f"- Macro precision: {_fmt(multiclass_overall['macro_precision'])}",
        f"- Macro recall: {_fmt(multiclass_overall['macro_recall'])}",
        f"- Macro F1: {_fmt(multiclass_overall['macro_f1'])}",
    ])

    if regime_tables:
        lines.extend([
            "",
            "## Full-Training vs Clear-Training Comparison",
        ])
        summary_table = regime_tables["regime_comparison_summary"]
        for _, row in summary_table.iterrows():
            lines.append(
                f"- {row['training_regime']} / {row['subgroup']}: "
                f"macro_f1={_fmt(row['macro_f1'])}, micro_f1={_fmt(row['micro_f1'])}, "
                f"macro_auprc={_fmt(row['macro_auprc'])}, macro_auroc={_fmt(row['macro_auroc'])}"
            )

    if not ablation_overall.empty:
        lines.extend([
            "",
            "## Modality Ablations",
        ])
        for _, row in ablation_overall.iterrows():
            lines.append(
                f"- {row['ablation']}: macro_auroc={_fmt(row['macro_auroc'])}, "
                f"macro_auprc={_fmt(row['macro_auprc'])}, macro_f1={_fmt(row['macro_f1'])}, "
                f"micro_f1={_fmt(row['micro_f1'])}"
            )

    if bootstrap_tables:
        lines.extend([
            "",
            "## Bootstrap Confidence Intervals",
        ])
        overall_ci = bootstrap_tables.get("bootstrap_ci_overall", pd.DataFrame())
        if not overall_ci.empty and {"experiment", "metric"}.issubset(overall_ci.columns):
            for metric_name in ["macro_auroc", "macro_auprc", "macro_f1", "micro_f1"]:
                metric_row = overall_ci.loc[
                    (overall_ci["experiment"] == "full") & (overall_ci["metric"] == metric_name)
                ]
                if metric_row.empty:
                    continue
                row = metric_row.iloc[0]
                lines.append(
                    f"- Full {metric_name}: {_fmt(row['estimate'])} "
                    f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}]"
                )

    if not nested_metrics.empty:
        nested_overall = nested_metrics.loc[nested_metrics["row_type"] == "aggregate"]
        if not nested_overall.empty:
            row = nested_overall.iloc[0]
            lines.extend([
                "",
                "## Nested Threshold Optimization",
                f"- Nested macro AUROC: {_fmt(row['macro_auroc'])}",
                f"- Nested macro AUPRC: {_fmt(row['macro_auprc'])}",
                f"- Nested macro F1: {_fmt(row['macro_f1'])}",
                f"- Nested micro F1: {_fmt(row['micro_f1'])}",
            ])
            if not nested_threshold_summary.empty:
                for _, threshold_row in nested_threshold_summary.iterrows():
                    label_name = threshold_row["label"] if "label" in threshold_row else threshold_row.iloc[0]
                    lines.append(
                        f"- {label_name} threshold mean/median: "
                        f"{_fmt(threshold_row['threshold_mean'])} / {_fmt(threshold_row['threshold_median'])}"
                    )

    if not pairwise_metrics.empty:
        lines.extend([
            "",
            "## Pairwise Binary Diagnosis Results",
        ])
        for _, row in pairwise_metrics.iterrows():
            lines.append(
                f"- {row['pair_name']} ({row['analysis_mode']}): "
                f"AUROC={_fmt(row['auroc'])}, AUPRC={_fmt(row['auprc'])}, "
                f"F1={_fmt(row['f1'])}, balanced_accuracy={_fmt(row['balanced_accuracy'])}"
            )

    if not lodo_pooled_metrics.empty:
        pooled_overall = lodo_pooled_metrics.loc[lodo_pooled_metrics["row_type"] == "aggregate"]
        if not pooled_overall.empty:
            row = pooled_overall.iloc[0]
            lines.extend([
                "",
                "## Leave-One-Dataset-Out Results",
                f"- Pooled macro AUROC: {_fmt(row['macro_auroc'])}",
                f"- Pooled macro AUPRC: {_fmt(row['macro_auprc'])}",
                f"- Pooled macro F1: {_fmt(row['macro_f1'])}",
                f"- Pooled micro F1: {_fmt(row['micro_f1'])}",
            ])
            if not lodo_per_dataset_metrics.empty:
                per_dataset_aggregate = lodo_per_dataset_metrics.loc[
                    lodo_per_dataset_metrics["row_type"] == "aggregate"
                ]
                for _, dataset_row in per_dataset_aggregate.iterrows():
                    lines.append(
                        f"- {dataset_row['held_out_dataset']}: "
                        f"macro_f1={_fmt(dataset_row['macro_f1'])}, "
                        f"macro_auprc={_fmt(dataset_row['macro_auprc'])}, "
                        f"macro_auroc={_fmt(dataset_row['macro_auroc'])}"
                    )

    if asd_threshold_analysis is not None and not asd_threshold_analysis.empty:
        lines.extend([
            "",
            "## Threshold Analysis",
        ])
        full_thresholds = asd_threshold_analysis.loc[
            asd_threshold_analysis["subgroup"] == "full_sample"
        ].sort_values(["label", "threshold"])
        for label_name in list(dict.fromkeys(full_thresholds["label"].astype(str).tolist())):
            label_thresholds = full_thresholds.loc[full_thresholds["label"] == label_name]
            threshold_05 = label_thresholds.loc[
                np.isclose(label_thresholds["threshold"].to_numpy(dtype=float), 0.5)
            ]
            if not threshold_05.empty:
                row = threshold_05.iloc[0]
                lines.append(
                    f"- {label_name} at 0.5: precision={_fmt(row['precision'])}, "
                    f"recall={_fmt(row['recall'])}, specificity={_fmt(row['specificity'])}, "
                    f"F1={_fmt(row['f1'])}"
                )
            if asd_threshold_operating_points is not None and not asd_threshold_operating_points.empty:
                best_f1_row = asd_threshold_operating_points.loc[
                    (asd_threshold_operating_points["label"] == label_name)
                    & (asd_threshold_operating_points["subgroup"] == "full_sample")
                    & (asd_threshold_operating_points["operating_point"] == "best_f1")
                ]
                if not best_f1_row.empty:
                    row = best_f1_row.iloc[0]
                    lines.append(
                        f"- {label_name} best full-sample F1 threshold={_fmt(row['threshold'])} "
                        f"(F1={_fmt(row['f1'])}, recall={_fmt(row['recall'])})."
                    )

    if asd_error_analysis is not None and not asd_error_analysis.empty:
        lines.extend([
            "",
            "## ASD Error Analysis",
        ])
        for error_type in ["false_positive", "false_negative"]:
            subset = asd_error_analysis.loc[
                (asd_error_analysis["analysis_type"] == "diagnosis_composition")
                & (asd_error_analysis["error_type"] == error_type)
            ]
            if subset.empty:
                continue
            top_row = subset.sort_values("count", ascending=False).iloc[0]
            lines.append(
                f"- Top {error_type.replace('_', ' ')} composition: "
                f"{top_row['diagnosis_composition']} ({int(top_row['count'])})."
            )

    lines.extend([
        "",
        "## Interpretation Notes",
    ])
    lines.extend(
        f"- {bullet}"
        for bullet in build_interpretation_bullets(
            multilabel_oof=multilabel_oof,
            per_label_metrics=per_label,
            control_metrics=control_metrics,
            regime_summary=regime_tables.get("regime_comparison_summary") if regime_tables else None,
            ablation_overall=ablation_overall,
            ablation_per_label=ablation_per_label,
            asd_threshold_analysis=asd_threshold_analysis,
            asd_threshold_operating_points=asd_threshold_operating_points,
            asd_error_analysis=asd_error_analysis,
        )
    )

    lines.extend([
        "",
        "## Generated Tables",
    ])
    for name, path in sorted(table_paths.items()):
        lines.append(f"- `{name}`: `{_relative_or_absolute(path, report_path)}`")

    lines.extend([
        "",
        "## Generated Figures",
    ])
    for name, path in sorted(figure_paths.items()):
        lines.append(f"- `{name}`: `{_relative_or_absolute(path, report_path)}`")

    lines.append("")
    return "\n".join(lines)


def build_interpretation_bullets(
    *,
    multilabel_oof: pd.DataFrame,
    per_label_metrics: pd.DataFrame,
    control_metrics: pd.Series,
    regime_summary: Optional[pd.DataFrame] = None,
    ablation_overall: Optional[pd.DataFrame] = None,
    ablation_per_label: Optional[pd.DataFrame] = None,
    asd_threshold_analysis: Optional[pd.DataFrame] = None,
    asd_threshold_operating_points: Optional[pd.DataFrame] = None,
    asd_error_analysis: Optional[pd.DataFrame] = None,
) -> list[str]:
    """Generate concise data-driven interpretation bullets for the markdown report."""

    bullets: list[str] = []
    strongest_label_row = per_label_metrics.loc[
        per_label_metrics["auprc"].fillna(-np.inf).idxmax()
    ]
    bullets.append(
        f"The strongest multilabel target by AUPRC is {strongest_label_row['label']} "
        f"({_fmt(strongest_label_row['auprc'])})."
    )

    control_mask = multilabel_oof["is_clean_control"].astype(bool) if "is_clean_control" in multilabel_oof.columns else pd.Series(False, index=multilabel_oof.index)
    if control_mask.any():
        control_rows = multilabel_oof.loc[control_mask]
        pred_cols = [column for column in control_rows.columns if column.endswith("_pred")]
        false_positive_any = float((control_rows[pred_cols].sum(axis=1) > 0).mean()) if pred_cols else np.nan
        bullets.append(
            "Among clean controls, the proportion receiving at least one false-positive label is "
            f"{_fmt(false_positive_any)}."
        )
    bullets.append(
        "Derived clean-control evaluation treats the absence of all four target labels as the control prediction."
    )

    if ablation_overall is not None and not ablation_overall.empty:
        full_row = ablation_overall.loc[ablation_overall["ablation"] == "all_features"]
        no_mimicry_row = ablation_overall.loc[ablation_overall["ablation"] == "no_mimicry"]
        if not full_row.empty and not no_mimicry_row.empty:
            delta = float(full_row.iloc[0]["macro_f1"] - no_mimicry_row.iloc[0]["macro_f1"])
            if delta > 0:
                bullets.append(
                    f"Mimicry features improve overall macro F1 by {_fmt(delta)} relative to removing mimicry."
                )
            elif delta < 0:
                bullets.append(
                    f"Removing mimicry improves overall macro F1 by {_fmt(abs(delta))}."
                )
    if ablation_per_label is not None and not ablation_per_label.empty:
        full_asd = ablation_per_label.loc[
            (ablation_per_label["ablation"] == "all_features")
            & (ablation_per_label["label"] == "ASD")
        ]
        no_mimicry_asd = ablation_per_label.loc[
            (ablation_per_label["ablation"] == "no_mimicry")
            & (ablation_per_label["label"] == "ASD")
        ]
        if not full_asd.empty and not no_mimicry_asd.empty:
            delta = float(full_asd.iloc[0]["auprc"] - no_mimicry_asd.iloc[0]["auprc"])
            if delta > 0:
                bullets.append(
                    f"Mimicry also helps ASD specifically, increasing ASD AUPRC by {_fmt(delta)}."
                )
            elif delta < 0:
                bullets.append(
                    f"ASD AUPRC is higher without mimicry by {_fmt(abs(delta))}."
                )

    if regime_summary is not None and not regime_summary.empty:
        clear_case_delta = _regime_delta(regime_summary, subgroup="clear_case", metric="macro_f1")
        if pd.notna(clear_case_delta):
            if clear_case_delta > 0:
                bullets.append(
                    f"Clear-training improves clear-case macro F1 by {_fmt(clear_case_delta)} relative to full-training."
                )
            elif clear_case_delta < 0:
                bullets.append(
                    f"Full-training outperforms clear-training on clear cases by {_fmt(abs(clear_case_delta))} macro F1."
                )
            else:
                bullets.append("Full-training and clear-training are tied on clear-case macro F1.")

        comorbid_delta = _regime_delta(regime_summary, subgroup="comorbid_case", metric="macro_f1")
        if pd.notna(comorbid_delta):
            if comorbid_delta < 0:
                bullets.append(
                    f"Full-training generalizes better to comorbid cases by {_fmt(abs(comorbid_delta))} macro F1."
                )
            elif comorbid_delta > 0:
                bullets.append(
                    f"Clear-training improves comorbid-case macro F1 by {_fmt(comorbid_delta)}."
                )

    if asd_threshold_analysis is not None and not asd_threshold_analysis.empty:
        threshold_source = asd_threshold_analysis
        if "label" in threshold_source.columns:
            threshold_source = threshold_source.loc[threshold_source["label"] == "ASD"]
        full_thresholds = threshold_source.loc[
            threshold_source["subgroup"] == "full_sample"
        ].sort_values("threshold")
        threshold_05 = full_thresholds.loc[np.isclose(full_thresholds["threshold"].to_numpy(dtype=float), 0.5)]
        if not threshold_05.empty and asd_threshold_operating_points is not None:
            operating_point_source = asd_threshold_operating_points
            if "label" in operating_point_source.columns:
                operating_point_source = operating_point_source.loc[operating_point_source["label"] == "ASD"]
            best_f1_row = operating_point_source.loc[
                (operating_point_source["subgroup"] == "full_sample")
                & (operating_point_source["operating_point"] == "best_f1")
            ]
            if not best_f1_row.empty:
                baseline = threshold_05.iloc[0]
                best = best_f1_row.iloc[0]
                if pd.notna(best["threshold"]):
                    bullets.append(
                        f"For ASD screening, the best-F1 threshold is {_fmt(best['threshold'])}; "
                        f"the default 0.5 operating point yields recall={_fmt(baseline['recall'])} "
                        f"and specificity={_fmt(baseline['specificity'])}."
                    )
                    if pd.notna(baseline["recall"]) and baseline["recall"] < 0.80:
                        bullets.append(
                            "The current 0.5 ASD operating point is relatively conservative for a screening use case."
                        )
                    elif pd.notna(baseline["recall"]) and baseline["recall"] >= 0.90:
                        bullets.append(
                            "The current 0.5 ASD operating point is relatively liberal for screening, prioritizing sensitivity."
                        )

    if asd_error_analysis is not None and not asd_error_analysis.empty:
        fp_gender = asd_error_analysis.loc[
            (asd_error_analysis["analysis_type"] == "gender")
            & (asd_error_analysis["error_type"] == "false_positive")
        ]
        fn_gender = asd_error_analysis.loc[
            (asd_error_analysis["analysis_type"] == "gender")
            & (asd_error_analysis["error_type"] == "false_negative")
        ]
        if not fp_gender.empty:
            top_fp_gender = fp_gender.sort_values("count", ascending=False).iloc[0]
            bullets.append(
                f"ASD false positives are most frequent in the `{top_fp_gender['gender']}` group "
                f"({int(top_fp_gender['count'])})."
            )
        if not fn_gender.empty:
            top_fn_gender = fn_gender.sort_values("count", ascending=False).iloc[0]
            bullets.append(
                f"ASD false negatives are most frequent in the `{top_fn_gender['gender']}` group "
                f"({int(top_fn_gender['count'])})."
            )

    return bullets


def _regime_delta(summary: pd.DataFrame, *, subgroup: str, metric: str) -> float:
    subset = summary.loc[summary["subgroup"] == subgroup].set_index("training_regime")
    if "full" not in subset.index or "clear" not in subset.index:
        return np.nan
    return float(subset.loc["clear", metric] - subset.loc["full", metric])


def _sum_helper(frame: pd.DataFrame, column: str) -> int:
    if column not in frame.columns:
        return 0
    return int(frame[column].sum())


def _fmt(value: Any) -> str:
    if pd.isna(value):
        return "NaN"
    return f"{float(value):.4f}"


def _relative_or_absolute(path: Path, report_path: Path) -> str:
    try:
        return str(path.relative_to(report_path.parent))
    except ValueError:
        return str(path)
