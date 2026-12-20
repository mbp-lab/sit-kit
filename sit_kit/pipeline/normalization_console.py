"""Aggregate-only console output shared by normalization and saved QC inspection."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .normalization_counts import (
    OUTPUT_MIN_PEERS, OUTPUT_THRESHOLD_PCT, SOURCE_MIN_PER_SECOND, OutputTotals, SourceTotals,
)
from .normalization_qc import OUTCOMES
from .normalization_review import Review


# Only display known public codes, never tool diagnostics or path-like reasons.
FAILURE_REASONS = frozenset("""
    ambiguous_artifact artifact_failed_status artifact_path_mismatch copy_error decode_error
    duplicate_key encode_error invalid_artifact invalid_metadata invalid_output_metadata
    missing_artifact missing_output missing_output_duration missing_output_fps missing_source
    missing_time_base no_output_frames no_video_stream noncanonical_output output_name_collision
    output_probe_error probe_error stale_artifact unmatched_artifact unreadable_output
    unreadable_probe unreadable_source
""".split())

WARNING_MEANINGS = {
    "missing_source_duration": "No usable source duration",
    "missing_source_frames": "No usable raw frame count",
    "invalid_avg_frame_rate": "Unusable average rate",
    "invalid_r_frame_rate": "Unusable reported frame rate",
    "invalid_stream_duration": "Invalid stream duration",
    "invalid_format_duration": "Invalid container duration",
    "invalid_nb_read_frames": "Invalid counted frames",
    "invalid_nb_frames": "Invalid declared frames",
    "source_probe_warning": "Source probe diagnostic",
    "output_probe_warning": "Output probe diagnostic",
    "encoder_warning": "Encoder diagnostic",
    "decode_warning": "Decoder diagnostic",
    "uncertain_output_frames": "Uncertain decoded frame count",
    "output_frame_count_mismatch": "Decoded and probed counts differ",
    "override_applied": "Timing assumption used",
    "historical_override_unknown": "Cached video with unknown source rate",
    "cached_low_fps": "Cached video below the conversion minimum",
}


def dataset_label(name):
    """Keep control characters and paths out of terminal output."""
    if not name.isprintable() or "/" in name or "\\" in name:
        return "[dataset]"
    return name[:40]


@dataclass
class DatasetSummary:
    name: str
    state: str
    counts: tuple
    activity: Counter
    warnings: Counter
    peers: Counter
    diagnostics: list[str]
    outputs: OutputTotals | None
    sources: SourceTotals | None
    has_report: bool


def frame_summary(totals):
    prefix = "Normalized frames | "
    if not totals.validated:
        return prefix + "no outputs"
    if not totals.compared:
        return (prefix + f"0/{totals.validated} compared, {totals.unassessed} unassessed "
                f"(need usable counts and {OUTPUT_MIN_PEERS}+ peers)")
    return (prefix + f"{totals.compared}/{totals.validated} compared, {totals.low} low, "
            f"{totals.high} high, {totals.unassessed} unassessed "
            f"(±{OUTPUT_THRESHOLD_PCT}% of peer median)")


def source_summary(dataset):
    s = dataset.sources
    return (f"Source frames/output s <{SOURCE_MIN_PER_SECOND}: "
            f"{s.sparse} sparse ({_number(s.ids, 'ID')}), {s.unassessed} unassessed")


def review_hint(datasets):
    completed = [d for d in datasets if d.outputs is not None]
    output = any(d.outputs.needs_review for d in completed)
    location = ""
    if any(d.has_report for d in completed):
        location = "Private processed/qc/normalization_review.txt"
        if len(datasets) > 1:
            location += " (Report yes)"
    note = ""
    if any(d.sources.sparse or d.sources.unassessed for d in completed):
        flags = "--source-qc --show-ids"
    elif any(d.counts[1] > d.outputs.validated for d in completed):
        flags = "--show-ids"
        if output:
            note = " (add --output-qc for outputs)"
    elif output:
        flags = "--output-qc --show-ids"
    elif any(d.counts[-1] for d in completed):
        flags = "--verbose"
    else:
        return location
    prefix = location + " | From QC" if location else "From processed/qc/"
    if "--show-ids" in flags:
        prefix += " in private"
    return (f"{prefix}{note} run "
            f"python -B -m sit_kit.pipeline.review_normalization --qc-dir . {flags}")


def _peer_group(record):
    if record.comparison.startswith("inconclusive_multiple_"):
        return "mixed profiles"
    if not record.comparison:
        return "unavailable"
    if not record.peer_count:
        return "no compatible peers"
    return "one peer" if record.peer_count == 1 else "multiple peers"


def _warning_lines(codes):
    if not codes:
        return
    yield f"  {'Warning code':<31} Valid  Held   Low  Fail   All"
    for code in sorted(codes, key=lambda code: (-codes[code].total(), code)):
        counts = codes[code]
        numbers = "".join(f"{counts[key]:6}" for key in OUTCOMES)
        label = code if code in WARNING_MEANINGS else "[other]"
        meaning = WARNING_MEANINGS.get(code, "See full report")
        yield f"  {label:<31}{numbers}{counts.total():6}  {meaning}"


def _breakdown(counts):
    return ", ".join(f"{label} ({count})" for label, count in sorted(counts.items()))


def _known(count):
    return "?" if count is None else count


def _number(count, noun):
    return f"{_known(count)} {noun}{'' if count == 1 else 's'}"


def summarize(summary, records, *, review=None, has_report=False, checks_failed=False):
    """Keep only aggregates between datasets. An interrupted run has no final deficit."""
    held_ids, failed_ids = set(), set()
    codes = defaultdict(Counter)
    peers, rates, fallback = Counter(), Counter(), Counter()
    warned_valid = 0
    origins = {"avg_frame_rate": "average FPS", "r_frame_rate": "reported FPS",
               "count_over_duration": "count/duration", "unknown": "unknown FPS"}
    for record in records:
        if record.outcome == "manual_review":
            held_ids.add(record.id)
            peers[_peer_group(record)] += 1
        elif record.outcome == "failed":
            failed_ids.add(record.id)
        # Historical diagnostics already occur in warnings. Never count them twice.
        warnings = set(record.warnings) | set(record.historical_warnings)
        for code in warnings:
            codes[code][record.outcome] += 1
        origin = record.source_fps_origin
        rates[origin if origin in origins else "unavailable"] += 1
        if "invalid_avg_frame_rate" in warnings:
            fallback[origins.get(origin, "unavailable")] += 1
        if warnings and record.outcome == "validated":
            warned_valid += 1

    eligible = summary["eligible"]
    outcomes = summary["outcomes"]
    counts = (summary["discovered"], eligible, outcomes["validated"], outcomes["manual_review"],
              len(held_ids), outcomes["excluded_low_fps"], outcomes["failed"],
              summary["newly_incomplete"], summary["warning_clips"])
    state = "completed"
    if summary["state"] == "completed" and review is None and not checks_failed:
        review = Review(summary, records)
    outputs = review.outputs if review else None
    sources = review.sources if review else None
    diagnostics = []
    if summary["state"] != "completed":
        state = "interrupted"
        if eligible is None:
            counts = (summary["discovered"], *([None] * (len(counts) - 1)))
    elif not eligible:
        state = "empty"
    else:
        if (outputs and not summary["review_rows"] and not outputs.needs_review
                and not sources.sparse and not sources.unassessed):
            state = "clean"
        diagnostics = [
            f"{_number(summary['pre_normalization_exclusions'], 'pre-QC exclusion')}, "
            f"{summary['processed']} processed, {eligible - outcomes['validated']} withheld",
            f"{_number(outcomes['manual_review'], 'manual timing decision')} "
            f"({_number(len(held_ids), 'ID')}), "
            f"{_number(outcomes['failed'], 'hard failure')} ({_number(len(failed_ids), 'ID')})",
            f"{_number(summary['warning_clips'], 'clip')} with warnings "
            f"({warned_valid} validated), "
            f"{_number(summary['review_rows'], 'review CSV row')} including warned validations",
            "Source FPS origins  |  " + _breakdown(rates),
        ]
        if fallback:
            diagnostics.append("Rate with unusable average  |  " + _breakdown(fallback))
        if peers:
            diagnostics.append("Held clips by strict comparison  |  " + _breakdown(peers))
            if codes.get("missing_source_duration", Counter()).total() == eligible:
                diagnostics.append("All sources lack usable duration. Strict comparisons require "
                                   "warning-free peers with positive source duration.")
        if codes:
            diagnostics.append("Warning counts overlap outcomes.")
            diagnostics.extend(_warning_lines(codes))
    warnings = Counter({code: values.total() for code, values in codes.items()})
    return DatasetSummary(dataset_label(summary["dataset"]), state, counts,
                          Counter(summary["activity"]), warnings, peers, diagnostics, outputs,
                          sources, has_report)


def _highlights(datasets, eligible):
    warnings, peers = Counter(), Counter()
    for dataset in datasets:
        warnings.update(dataset.warnings)
        peers.update(dataset.peers)
    missing = warnings.pop("missing_source_duration", 0)
    invalid = warnings.pop("invalid_avg_frame_rate", 0)
    notes = []
    if missing:
        notes.append(f"{_number(missing, 'source')} missing duration")
    if invalid:
        notes.append(_number(invalid, "unusable average rate"))
    ordered = sorted(warnings, key=lambda code: (-warnings[code], code))
    available = 2 - len(notes)
    for code in ordered[:available]:
        notes.append(f"{WARNING_MEANINGS.get(code, 'Other warning')} ({warnings[code]})")
    if len(ordered) > available:
        notes.append("additional warnings")
    if notes:
        yield ", ".join(notes) + "."
    if peers and missing == eligible:
        yield "No strict timing comparisons."
    elif peers and peers["no compatible peers"] == peers.total():
        yield "No compatible strict peers."
    elif peers and peers["multiple peers"] != peers.total():
        yield "Strict comparisons  |  " + _breakdown(peers)


def _table(datasets, partial, *, reports=True):
    headings = ("Dataset", "Run", "Files", "Eligible", "Valid", "Held", "Held IDs", "Low FPS",
                "Failed", "Incomplete IDs", "Warn", "Sparse", "IDs", "Src?", "Low", "High", "Out?")
    rows = []
    for d in datasets:
        s, o = d.sources, d.outputs
        checks = ((s.sparse, s.ids, s.unassessed, o.low, o.high, o.unassessed)
                  if s else (None,) * 6)
        rows.append((d.name, d.state, *d.counts, *checks))
    totals = [sum(col) if None not in col else None for col in list(zip(*rows))[2:]]
    if reports:
        headings += ("Report",)
        rows = [(*row, "yes" if d.has_report else "-") for row, d in zip(rows, datasets)]
        totals.append("")
    rows.append(("Total", "partial" if partial else "", *totals))
    widths = [max(len(str(_known(v))) for v in column) for column in zip(headings, *rows)]
    for row in (headings, *rows):
        yield " ".join(str(_known(v)).rjust(w) for v, w in zip(row, widths)).rstrip()
    yield (f"Sparse <{SOURCE_MIN_PER_SECOND} source frames/output s. Src? and Out? unassessed. "
           "Low/High refer to output length. ID totals count dataset-ID pairs.")


def format_summary(datasets, *, verbose=False, batch=False):
    if not datasets:
        return "No datasets selected (empty)."
    totals = [sum(col) if None not in col else None for col in zip(*(d.counts for d in datasets))]
    files, eligible, valid, held, ids, low, failed, missing, warned = totals
    partial = any(d.state == "interrupted" for d in datasets)
    if len(datasets) == 1 and not batch:
        dataset = datasets[0]
        state = dataset.state
        if state in ("clean", "empty"):
            state = f"completed ({state})"
        lines = [f"{dataset.name} {state}  |  {_number(files, 'file')} found, "
                 f"{_number(eligible, 'eligible clip')}, {_known(valid)} validated"]
        if eligible != 0 or partial:
            lines.append(f"{_known(held)} held ({_number(ids, 'ID')}), {_known(low)} low FPS, "
                         f"{_known(failed)} failed  |  "
                         f"{_number(missing, 'ID')} incomplete after validation")
    else:
        lines = list(_table(datasets, partial, reports=not batch))

    if eligible:
        activity = Counter()
        for dataset in datasets:
            activity.update(dataset.activity)
        activity_line = (f"{_number(activity['probe_hits'], 'probe')} reused, "
                         f"{_number(activity['normalized_hits'], 'cached output')} checked, "
                         f"{_number(activity['encoder_attempts'], 'encoder attempt')}")
        if verbose or activity["copies"] or activity["encoder_failures"]:
            copies = "1 copy" if activity["copies"] == 1 else f"{activity['copies']} copies"
            activity_line += (f", {copies}, "
                              f"{_number(activity['encoder_failures'], 'encoder failure')}")
        lines.append(activity_line)
    if len(datasets) == 1 and not batch and datasets[0].outputs is not None:
        lines[0] += " | " + source_summary(datasets[0])
        lines.append(frame_summary(datasets[0].outputs))
    if partial:
        lines.append("Partial counts only. Check storage and QC before using results.")
    elif verbose:
        for dataset in datasets:
            if batch:
                lines.append(f"[{dataset.name}]")
            lines.extend(dataset.diagnostics)
    else:
        notes = " ".join(_highlights(datasets, eligible))
        if notes:
            lines.append(notes)
    if not verbose and not batch and (hint := review_hint(datasets)):
        lines.append(hint)
    return "\n".join(lines)
