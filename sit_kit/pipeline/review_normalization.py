"""Inspect completed schema-v2 QC pairs without starting a normalization run."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import dataclass, replace
from itertools import groupby
import json
import math
from pathlib import Path, PureWindowsPath
import re
import stat
from statistics import mean, median
import sys

from .normalization_console import (
    FAILURE_REASONS, WARNING_MEANINGS, dataset_label, format_summary, frame_summary, summarize,
)
from .normalization_counts import (
    DURATION_ORIGINS, FRAME_ORIGINS, OUTPUT_MIN_PEERS, OUTPUT_RATE_ORIGINS, OUTPUT_THRESHOLD_PCT,
    RATE_ORIGINS, RAW_MIN_PEERS, compare_outputs, output_totals, reference_groups,
)
from .normalization_private import export_review, review_available
from .normalization_qc import _COLUMNS, OUTCOMES, PROFILE, ClipResult, compare
from .normalization_review import Review, coverage, render_private


_REASONS = {
    "manual_review": ("unknown_fps",),
    "excluded_low_fps": ("below_minimum_fps",),
    "validated": ("validation_passed",),
    "failed": FAILURE_REASONS,
}
_STATS = ("median_frames", "p10_frames", "p90_frames", "median_duration_s", "median_fps",
          "difference_pct")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes invalid arguments, which may contain private paths.
        raise ValueError


def _require(condition):
    if not condition:
        raise ValueError


def _snapshot(path):
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode))
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unique_object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def _count(value):
    _require(type(value) is int and value >= 0)
    return value


def _check_summary(summary):
    _require(_count(summary["schema_version"]) == 2 and summary["profile"] == PROFILE)
    _require(summary["state"] == "completed" and summary["storage_check_required"] is False
             and summary["storage_reason"] is None)
    for key in ("run_id", "dataset", "sit_version"):
        value = summary[key]
        _require(isinstance(value, str) and value.strip() and value.isprintable())
    eligible = _count(summary["eligible"])
    _require(_count(summary["processed"]) == eligible)
    discovered, excluded = summary["discovered"], summary["pre_normalization_exclusions"]
    if discovered is None:
        _require(excluded is None)
    else:
        _require(_count(discovered) == eligible + _count(excluded))


def _codes(value):
    codes = value.split("|") if value else []
    _require(all(code in WARNING_MEANINGS for code in codes))
    return codes


def _timing(value):
    if not value:
        return None
    number = float(value)
    _require(math.isfinite(number) and number > 0)
    return number


def _check_evidence(rows):
    """Reproduce the v2 comparison from scratch without changing the saved results."""
    keys = Counter((r.id, r.clip) for r in rows)
    fresh = [replace(r, comparison="", peer_count=0, **dict.fromkeys(_STATS)) for r in rows]
    compare(fresh)
    for saved, expected in zip(rows, fresh, strict=True):
        if saved.outcome == "manual_review":
            _require(keys[saved.id, saved.clip] == 1)
        _require(saved.comparison == expected.comparison)
        _require(saved.peer_count == expected.peer_count)
        _require(all(getattr(saved, k) == getattr(expected, k) for k in _STATS))


def _record(row, summary):
    _require(all(row[key] == summary[key] for key in ("run_id", "dataset", "sit_version")))
    for key in ("id", "clip"):
        _require(row[key].strip() and "/" not in row[key] and not PureWindowsPath(row[key]).root)
    _require(row["outcome"] in OUTCOMES and row["reason"] in _REASONS[row["outcome"]])
    _require(row["stage"] in ("probe", "normalize", "validate"))
    _require(row["route"] in ("", "cached", "cache_rejected", "copy", "encode"))
    _require(row["source_fps_origin"] in ("", "unknown", *RATE_ORIGINS))
    _require(row["source_frames_origin"] in ("", *FRAME_ORIGINS))
    _require(not row["source_resolution"] or
             re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", row["source_resolution"]))
    for flag in ("probe_hit", "override_applied", "override_configured"):
        _require(row[flag] in ("True", "False"))
    _require(row["output_frames_origin"] in ("", "nb_read_frames"))
    _require(row["output_fps_origin"] in ("", *OUTPUT_RATE_ORIGINS))
    _require(row["output_duration_origin"] in ("", *DURATION_ORIGINS))
    stats = {key: float(row[key]) if row[key] else None for key in _STATS}
    _require(all(v is None or math.isfinite(v) for v in stats.values()))

    record = ClipResult(
        row["dataset"], row["sit_version"], row["id"], row["clip"],
        outcome=row["outcome"], reason=row["reason"], stage=row["stage"], route=row["route"],
        probe_hit=row["probe_hit"] == "True", warnings=_codes(row["warnings"]),
        override_configured=row["override_configured"] == "True",
        override_applied=row["override_applied"] == "True",
        assumed_fps=_timing(row["assumed_fps"]),
        historical_warnings=_codes(row["historical_warnings"]),
        source_frames=int(row["source_frames"]) if row["source_frames"] else None,
        source_frames_origin=row["source_frames_origin"],
        source_resolution=row["source_resolution"],
        source_duration_s=_timing(row["source_duration_s"]), source_fps=_timing(row["source_fps"]),
        source_fps_origin=row["source_fps_origin"],
        output_frames=int(row["output_frames"]) if row["output_frames"] else None,
        output_frames_origin=row["output_frames_origin"],
        output_probe_frames=int(row["output_probe_frames"]) if row["output_probe_frames"] else None,
        output_fps=_timing(row["output_fps"]), output_fps_origin=row["output_fps_origin"],
        output_duration_s=_timing(row["output_duration_s"]),
        output_duration_origin=row["output_duration_origin"],
        comparison=row["comparison"], peer_count=_count(int(row["peer_count"])),
        **stats,
    )
    for count in (record.source_frames, record.output_frames, record.output_probe_frames):
        _require(count is None or count > 0)
    _require(record.peer_count < summary["eligible"])
    if record.outcome == "manual_review":
        _require(record.stage == "normalize" and not record.route)
        _require(record.source_fps is None and record.source_fps_origin in ("", "unknown"))
        _require(not record.override_configured and not record.override_applied
                 and record.assumed_fps is None)
        incompatible = {"override_applied", "historical_override_unknown", "cached_low_fps"}
        _require(incompatible.isdisjoint(record.warnings))
        # Match the exact writer spelling, including escaping and leading zeros.
        _require(row["override_candidate"] == record.csv_row(row["run_id"])["override_candidate"])
    else:
        _require(not row["override_candidate"])
        if record.outcome == "validated":
            _require(record.stage == "validate")
        elif record.outcome == "excluded_low_fps":
            _require(record.stage == "normalize")
    _require(set(record.historical_warnings) <= set(record.warnings))
    _require(row["action"] == record.action())
    return record


def _check_totals(summary, rows):
    _require(len(rows) == summary["eligible"])
    withheld = {r.id for r in rows if r.outcome != "validated"}
    _require(_count(summary["newly_incomplete"]) <= len(withheld))
    _require(_count(summary["warning_clips"]) == sum(bool(r.warnings) for r in rows))
    _require(_count(summary["review_rows"]) == sum(r.review for r in rows))
    outcomes = Counter(r.outcome for r in rows)
    activity = {
        "probe_hits": sum(r.probe_hit for r in rows),
        "normalized_hits": sum(r.route == "cached" for r in rows),
        "copies": sum(r.route == "copy" and r.stage == "validate" for r in rows),
        "encoder_attempts": sum(r.route == "encode" for r in rows),
        "encoder_failures": sum(r.route == "encode" and r.stage == "normalize" for r in rows),
    }
    for key, counts in (
        ("outcomes", {outcome: outcomes[outcome] for outcome in OUTCOMES}),
        ("activity", activity),
        ("overrides", {
            "configured": sum(r.override_configured for r in rows),
            "applied": sum(r.override_applied for r in rows),
            "historical_unknown": sum("historical_override_unknown" in r.warnings for r in rows),
        }),
        ("reasons", Counter(r.reason for r in rows)),
        ("warnings", Counter(w for r in rows for w in r.warnings)),
    ):
        _require(isinstance(summary[key], dict) and summary[key].keys() == counts.keys())
        _require(all(_count(summary[key][k]) == value for k, value in counts.items()))


def _python_key(record):
    # JSON's surrogate pairs for non-BMP characters would be two code points in Python.
    def literal(value):
        quoted = json.dumps(value, ensure_ascii=False)
        return quoted.encode("ascii", "backslashreplace").decode().replace("\x7f", r"\x7f")

    return f"({literal(record.id)}, {literal(record.clip)})"


def _table(header, rows):
    lines = [header, *rows]
    widths = [max(len(v) for v in column) for column in zip(*lines, strict=True)]
    for line in lines:
        yield "  ".join(v.ljust(w) if i in (0, len(header) - 1) else v.rjust(w)
                        for i, (v, w) in enumerate(zip(line, widths))).rstrip()


def _strict(record):
    if record.comparison.startswith("inconclusive_multiple_"):
        return "0 (mixed " + record.comparison.split("_")[-1] + ")"
    if not record.peer_count:
        return "0 (no compatible peers)"
    return "1 (single peer)" if record.peer_count == 1 else str(record.peer_count)


def _rate_labels(rates):
    """Round for display only. Preserve distinct labels even for very close rates."""
    labels = {rate: f"{rate:.3f}".rstrip("0").rstrip(".") for rate in rates if rate}
    frequency = Counter(labels.values())
    return {rate: str(rate).removesuffix(".0") if frequency[label] > 1 or label == "0" else label
            for rate, label in labels.items()}


def _raw_stats(group, rates):
    if group is None:
        return ["-"] * 5
    fps = rates[group.fps]
    label = f"{fps} FPS / {group.resolution or 'unknown size'} / {group.origin}"
    if group.n == 1:
        label += " (single peer)"
    return [str(group.n), f"{group.average:.1f}", str(group.minimum), str(group.maximum), label]


def _half_mean(row, options, references):
    usable = [g for g in options if g.n >= RAW_MIN_PEERS]
    if not usable or not row.source_frames or row.source_frames_origin not in FRAME_ORIGINS:
        return "Unknown"
    low = [references[g] for g in usable if g.at_most_half(row.source_frames)]
    if len(usable) == 1:
        return "Low" if low else "Above half"
    if not low:
        return "Above half in all"
    if len(low) == len(usable):
        return "Low in all"
    return f"Mixed ({', '.join(low)} low)"


def _timing_table(rows, holds):
    ids = len({r.id for r in holds})
    yield (f"Manual timing review | {len(holds)} clip{'s' if len(holds) != 1 else ''} | "
           f"{ids} ID{'s' if ids != 1 else ''}")
    strict = [_strict(r) for r in holds]
    common = len(set(strict)) == 1
    yield "Source FPS unknown." + (f" Strict peers {strict[0]}." if common else "")
    groups = list(reference_groups(rows, holds))
    uses = Counter(group for options in groups for group in options)
    lookup = any(len(options) > 1 for options in groups) or any(n > 1 for n in uses.values())
    references = {group: f"P{i}" for i, group in enumerate(uses, 1)}
    rates = _rate_labels(g.fps for g in uses)
    stats = ["N", "Mean", "Min", "Max", "Source FPS / size / count origin"]
    header = ["cfg.force_normalize key", "Raw"]
    if not common:
        header.append("Strict peers")
    show_duration = any(r.source_duration_s is not None for r in holds)
    if show_duration:
        header.append("Raw seconds")
    header.extend(["Profiles"] if lookup else stats)
    header.append("≤½ raw mean?")
    lines = []
    for r, peers, options in zip(holds, strict, groups, strict=True):
        line = [_python_key(r), str(r.source_frames or "-")]
        if not common:
            line.append(peers)
        if show_duration:
            line.append(str(r.source_duration_s or "-"))
        if lookup:
            line.append(", ".join(references[g] for g in options) or "-")
        else:
            line.extend(_raw_stats(options[0] if options else None, rates))
        line.append(_half_mean(r, options, references))
        lines.append(line)
    yield "Original frames from validated clips | Missing duration is allowed."
    yield from _table(header, lines)
    if lookup:
        yield "P labels are local profiles. Unknown source FPS can match several recording speeds."
        yield from _table(["Profile", "Clip", *stats], [
            [name, json.dumps(g.clip), *_raw_stats(g, rates)] for g, name in references.items()
        ])
    if not all(groups):
        yield "Dashes in the reference columns mean no qualifying profile."
    if any(not r.source_resolution for r in holds):
        yield "Unknown target size leaves resolution unconstrained."
    if any(not r.source_frames or not r.source_frames_origin for r in holds):
        yield "Missing raw count or count origin prevents a half-mean check."
    if any(g.n < RAW_MIN_PEERS for g in uses):
        yield "Singletons are shown but excluded from the half-mean check."
    yield "Count check only. Source rate and synchronization still need review."


def _details(rows):
    holds = sorted((r for r in rows if r.outcome == "manual_review"), key=lambda r: (r.id, r.clip))
    if holds:
        yield from _timing_table(rows, holds)
    else:
        yield "No timing holds remain." if rows else "Empty run. No timing holds remain."
    for outcome, title in (("failed", "Hard failures"), ("excluded_low_fps", "Low FPS exclusions")):
        selected = sorted((r for r in rows if r.outcome == outcome),
                          key=lambda r: (r.id, r.clip, r.reason))
        if not selected:
            continue
        actions = {r.action() for r in selected}
        yield f"{title} | {selected[0].action()}" if len(actions) == 1 else title
        for identifier, clips in groupby(selected, key=lambda r: r.id):
            yield f"  ID {json.dumps(identifier)}"
            for r in clips:
                timing = f" | {r.source_fps} FPS" if r.source_fps else ""
                action = f" | {r.action()}" if len(actions) > 1 else ""
                yield f"    clip {json.dumps(r.clip)} | {r.reason}{timing}{action}"


def _output_tables(groups, rates):
    frames, durations = [], []
    for group in groups:
        key = [json.dumps(group.clip), rates.get(group.fps, "-")]
        refs = group.references
        stats = ([f"{mean(refs):.1f}", f"{median(refs):.1f}", str(refs[0]), str(refs[-1])]
                 if refs else ["-"] * 4)
        counts = output_totals([group])
        flags = [str(counts.low), str(counts.high)] if counts.compared else ["-", "-"]
        frames.append([*key, str(len(refs)), *stats, str(counts.compared), *flags,
                       str(counts.unassessed)])
        for origin in DURATION_ORIGINS:
            times = [c.row.output_duration_s for c in group.checks
                     if c.row.output_duration_origin == origin and c.row.output_duration_s]
            if times:
                durations.append([*key, origin, str(len(times)), f"{min(times):.2f}",
                                  f"{median(times):.2f}", f"{max(times):.2f}"])

    yield ("Full reference counts by clip and output FPS. Each target uses the median of "
           f"{OUTPUT_MIN_PEERS}+ other IDs.")
    yield from _table(["Clip", "FPS", "Ref N", "Mean", "Median", "Min", "Max",
                       "Compared", "Low", "High", "Unassessed"], frames)
    if durations:
        yield "Validated output seconds by origin. Container (format) duration can include audio."
        yield from _table(["Clip", "FPS", "Origin", "N", "Min", "Median", "Max"], durations)
    else:
        yield "No output durations with a known origin."


def _private_outputs(checks, rates, verbose):
    selected = sorted((c for c in checks if verbose or c.reason or c.direction),
                      key=lambda c: (c.row.id, c.row.clip))
    if not selected:
        yield "No flagged or unassessed outputs."
        return
    yield "All validated outputs" if verbose else "Flagged and unassessed outputs"
    common = set.intersection(*(set(c.row.warnings) for c in selected))
    if common:
        yield "Warnings on every row below | " + ", ".join(sorted(common))
    for identifier, items in groupby(selected, key=lambda c: c.row.id):
        yield f"ID {json.dumps(identifier)}"
        for check in items:
            r = check.row
            label = check.reason or check.direction or "Within band"
            peers = check.peers if check.peers is not None else "-"
            middle = f"{check.median:.1f}" if check.median is not None else "-"
            pct = f"{check.difference_pct:+.2f}%" if check.difference_pct is not None else "-"
            seconds = f"{r.output_duration_s:.2f}" if r.output_duration_s else "-"
            rate = rates.get(r.output_fps, "-") if r.output_fps_origin else "-"
            yield (f"  clip {json.dumps(r.clip)} | {label} | output {r.output_frames or '-'} "
                   f"| peers {peers}, median {middle} | {pct} | {rate} FPS "
                   f"| {seconds} s ({r.output_duration_origin or '-'}) "
                   f"| raw {r.source_frames or '-'}")
            other = set(r.warnings) - common
            if other:
                yield "    Warnings | " + ", ".join(sorted(other))


def _output_details(rows, show_ids, verbose):
    groups = compare_outputs(rows)
    totals = output_totals(groups)
    yield frame_summary(totals)
    if not totals.validated:
        return
    rates = _rate_labels(g.fps for g in groups)
    checks = [check for group in groups for check in group.checks]
    flagged = defaultdict(set)
    reasons, warnings = Counter(), Counter()
    for c in checks:
        if c.direction:
            flagged[c.row.id].add(c.row.clip)
        if c.reason:
            reasons[c.reason] += 1
        warnings.update(set(c.row.warnings))
    repeated = sum(len(clips) >= 2 for clips in flagged.values())
    yield f"IDs flagged on 2+ clip keys | {repeated if totals.compared else '-'}"
    if reasons:
        yield "Unassessed | " + ", ".join(f"{n} {reason}" for reason, n in sorted(reasons.items()))
    if warnings:
        yield "Validated outputs with warnings | " + str(sum(bool(c.row.warnings) for c in checks))
    if verbose:
        yield (f"Display flags include differences of −{OUTPUT_THRESHOLD_PCT}% and "
               f"+{OUTPUT_THRESHOLD_PCT}%. Durations are context only.")
        yield ("References exclude timing assumptions and all warnings except missing source "
               "duration. Other reliable targets can still be compared.")
        if warnings:
            yield "Warnings | " + ", ".join(f"{k} ({v})" for k, v in sorted(warnings.items()))
    yield from _output_tables(groups, rates)
    if show_ids:
        yield from _private_outputs(checks, rates, verbose)
    yield ("Interpolation can give sparse source frames an ordinary output count. "
           "Differences may indicate truncation, pauses or wrong clip identity.")
    yield ("Similar-length swaps and systematic problems can escape this check. "
           "Verify original task events, recording order and timestamps before any correction.")


_INVALID = (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, csv.Error)


@dataclass(eq=False)
class _Pair:
    directory: Path
    before: tuple
    raw: bytes
    summary: dict
    rows: list

    def stable(self):
        # The JSON marker is published last. Check both identities after rendering.
        marker = self.directory / "normalization_summary.json"
        report = self.directory / "normalization_report.csv"
        try:
            return (marker.read_bytes() == self.raw
                    and self.before == (_snapshot(marker), _snapshot(report)))
        except _INVALID:
            return False


def _read_pair(directory):
    marker = directory / "normalization_summary.json"
    report = directory / "normalization_report.csv"
    before = _snapshot(marker), _snapshot(report)
    raw = marker.read_bytes()
    summary = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    _check_summary(summary)
    with report.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        _require(len(header) == len(_COLUMNS) and set(header) == set(_COLUMNS))
        rows = [_record(dict(zip(header, values, strict=True)), summary) for values in reader]
    _check_totals(summary, rows)
    _check_evidence(rows)
    return _Pair(directory, before, raw, summary, rows)


def _review(directory, show_ids, verbose=False, output_qc=False):
    pair = _read_pair(directory)
    rows = pair.rows
    if output_qc:
        sections = ["\n".join(_output_details(rows, show_ids, verbose))]
    else:
        sections = ["\n".join(_details(rows))] if show_ids else []
        if not show_ids or verbose:
            summary = summarize(pair.summary, rows,
                                has_report=review_available(directory, pair.summary))
            sections.append(format_summary([summary], verbose=verbose))
    _require(pair.stable())
    return "\n\n".join(sections)


def _load_registry():
    from sit_kit.data.datasets import initialize_active_datasets

    return initialize_active_datasets()


def _active_pairs(registry):
    """Reject every member of an ambiguous selection, including aliases of one QC area."""
    candidates, unavailable, pairs = [], [], {}
    names = Counter()
    for cfg in registry.values():
        label = "[dataset]"
        try:
            label = dataset_label(cfg.name)
            names[cfg.name] += 1
            directory = cfg.processed / "qc"
            info = directory.stat()
            candidates.append((cfg, directory, (info.st_dev, info.st_ino)))
        except (*_INVALID, AttributeError):
            unavailable.append(label)
    paths = Counter(identity for _, _, identity in candidates)
    for cfg, directory, identity in candidates:
        try:
            _require(names[cfg.name] == paths[identity] == 1)
            pair = _read_pair(directory)
            _require(pair.summary["dataset"] == cfg.name
                     and pair.summary["sit_version"] == cfg.sit_version.name)
            pairs[pair] = Review(pair.summary, pair.rows)
        except (*_INVALID, AttributeError):
            unavailable.append(dataset_label(cfg.name))
    runs = Counter(p.summary["run_id"] for p in pairs)
    for pair in list(pairs):
        if runs[pair.summary["run_id"]] > 1:
            unavailable.append(dataset_label(pair.summary["dataset"]))
            del pairs[pair]
    return pairs, unavailable


class _Changed(ValueError):
    """Drop unstable pairs and render again before disclosing anything."""


def _source_review(args, registry):
    if args.all_active:
        if registry is None:
            try:
                # The external configuration factory may include private paths in errors.
                with redirect_stdout(None), redirect_stderr(None):
                    registry = _load_registry()
            except Exception:
                print("Active configurations unavailable. Check the registry privately.",
                      file=sys.stderr)
                return 2
        if not registry:
            print("No active datasets selected (0/0 verified).")
            return 1
        pairs, unavailable = _active_pairs(registry)
    else:
        pair = _read_pair(Path(args.qc_dir[0]))
        pairs, unavailable = {pair: Review(pair.summary, pair.rows)}, []
    selected = len(pairs) + len(unavailable)

    def verify():
        changed = [pair for pair in pairs if not pair.stable()]
        if changed:
            raise _Changed(changed)

    while True:
        reviews = list(pairs.values())
        lines = []
        if args.all_active:
            lines.append(coverage(len(pairs), selected) + " | Counts cover verified datasets only.")
            lines.extend(f"{label} unavailable" for label in unavailable)
        if not pairs:
            print("\n".join(lines))
            return 1
        if args.show_ids or args.private_report_dir:
            private = render_private(reviews, selected=selected if args.all_active else None)
        if args.show_ids:
            lines = [private, *(f"{label} unavailable" for label in unavailable)]
        else:
            summaries = [
                summarize(r.summary, r.rows, review=r, has_report=(
                    not args.all_active and review_available(p.directory, r.summary)))
                for p, r in pairs.items()
            ]
            lines.append(format_summary(summaries, batch=args.all_active, verbose=args.verbose))
        try:
            verify()
            if args.private_report_dir:
                try:
                    export_review(Path(args.private_report_dir[0]), private, verify=verify)
                except _Changed:
                    raise
                except Exception:
                    print("Private export failed. Check the existing authorized directory "
                          "outside Git and its permissions.", file=sys.stderr)
                    return 2
                lines.append("Private review saved in a new review subdirectory.")
        except _Changed as error:
            if not args.all_active:
                raise
            for pair in error.args[0]:
                del pairs[pair]
                unavailable.append(dataset_label(pair.summary["dataset"]))
            continue
        print("\n".join(lines))
        return 1 if unavailable else 0


def main(argv=None, *, registry=None):
    parser = _Parser(prog="python -B -m sit_kit.pipeline.review_normalization",
                     description=__doc__, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--qc-dir", action="append", metavar="DIR",
                           help="One dataset's processed/qc/ directory")
    selection.add_argument("--all-active", action="count",
                           help="Review all active configurations. Requires --source-qc.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output-qc", action="store_true",
                      help="Inspect normalized frame counts by clip and output FPS.")
    mode.add_argument("--source-qc", action="store_true",
                      help="Check source frames per output second and existing QC outcomes.")
    parser.add_argument("--verbose", action="store_true",
                        help="Include diagnostics. With --output-qc --show-ids, list all outputs.")
    private = parser.add_mutually_exclusive_group()
    private.add_argument("--show-ids", action="store_true",
                         help="Show details in an authorized private terminal. "
                              "Terminals may be recorded.")
    private.add_argument("--private-report-dir", action="append", metavar="DIR",
                         help="With --source-qc, export to a new private subdirectory under "
                              "an existing authorized directory outside Git.")
    try:
        args = parser.parse_args(argv)
        if args.all_active:
            _require(args.all_active == 1 and args.source_qc)
        else:
            _require(len(args.qc_dir) == 1 and args.qc_dir[0].strip())
        if args.private_report_dir:
            _require(args.source_qc and len(args.private_report_dir) == 1
                     and args.private_report_dir[0].strip())
    except ValueError:
        print("Select one --qc-dir DIR or --all-active with --source-qc. "
              "See --help for compatible modes.", file=sys.stderr)
        return 2
    if args.show_ids and not getattr(sys.stdout, "isatty", lambda: False)():
        print("ID output needs a private interactive terminal. Remove redirection or --show-ids.",
              file=sys.stderr)
        return 2
    try:
        if args.source_qc:
            return _source_review(args, registry)
        print(_review(Path(args.qc_dir[0]), args.show_ids, args.verbose, args.output_qc))
    except (*_INVALID, ImportError, AttributeError):
        print("Cannot verify QC. Check storage and select a stable, completed schema-v2 "
              "summary and full report from the same run.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Review interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
