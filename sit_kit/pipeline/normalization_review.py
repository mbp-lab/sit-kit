"""Derived, private view of completed video QC observations. No data or media access."""

from collections import Counter, defaultdict
from json import dumps as quote

from .normalization_counts import (
    SOURCE_MIN_PER_SECOND, check_source, compare_outputs, output_totals, source_totals,
)
from .normalization_private import review_header


class Review:
    """One completed dataset. Never combine observations across runs or protocols."""

    def __init__(self, summary, rows):
        self.summary = summary
        self.rows = rows
        groups = compare_outputs(rows)
        self.outputs = output_totals(groups)
        self.checks = [check_source(c) for group in groups for c in group.checks]
        self.sources = source_totals(self.checks)

    def sparse_ids(self):
        clips = defaultdict(list)
        for check in self.checks:
            if check.sparse:
                row = check.output.row
                clips[row.id].append(row.clip)
        return sorted(clips.items(), key=lambda item: (-len(item[1]), item[0]))


def _rate(value):
    return str(value).removesuffix(".0") if value is not None else "unknown"


def _source_rate(row):
    origin = row.source_fps_origin or "unknown"
    if row.source_fps is None:
        return "source rate unknown"
    kind = "estimated" if origin == "count_over_duration" else "reported"
    return f"{kind} {_rate(row.source_fps)} ({origin})"


def _evidence(row, check=None):
    route = row.route or row.stage
    if row.override_configured:
        route += ", override configured"
    if row.override_applied:
        route += f", override applied (assumed {_rate(row.assumed_fps)} FPS)"
    if "historical_override_unknown" in row.warnings:
        route += ", historical override unknown"
    raw = f"raw {row.source_frames} ({row.source_frames_origin or 'unknown'})"
    if row.source_frames is None:
        raw = "raw count missing"
    if not check and row.output_frames is None and row.output_fps is None:
        return f"{raw} | {_source_rate(row)} | {route}"
    ratio = f"{check.ratio:.2f}" if check and check.ratio is not None else "-"
    probe = ""
    if row.output_probe_frames is not None and row.output_probe_frames != row.output_frames:
        probe = f", probe {row.output_probe_frames}"
    return (f"{raw} | "
            f"output {row.output_frames or '-'} at {_rate(row.output_fps)} FPS "
            f"({row.output_fps_origin or '-'}{probe}) | source/output s {ratio} | "
            f"{_source_rate(row)} | {route}")


def _identifier(identifier, clips):
    keys = ", ".join(quote(k) for k in sorted(clips))
    return f"ID {quote(identifier)}   {'clip' if len(clips) == 1 else 'clips'} {keys}"


def _counts(counter, limit=None):
    return ", ".join(f"{key} ({n})" for key, n in counter.most_common(limit)) or "none"


def _rates(rows):
    # Estimated rates can be different on almost every clip. Keep the summary short.
    counts = Counter(_source_rate(row) for row in rows)
    if len(counts) <= 8:
        return _counts(counts)
    rates = [row.source_fps for row in rows if row.source_fps is not None]
    return (f"{len(rates)} known, {len(rows) - len(rates)} unknown, "
            f"range {_rate(min(rates))} to {_rate(max(rates))}. "
            f"Most frequent | {_counts(counts, 5)}")


def _number(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _actions(review):
    s, o = review.sources, review.outputs
    summary = review.summary
    outcomes = summary["outcomes"]
    yield review_header(summary)
    yield (f"Review timing       {_number(s.sparse, 'validated clip')} below "
           f"{SOURCE_MIN_PER_SECOND} source frames per output second, {_number(s.ids, 'ID')} "
           f"({s.repeated} on multiple clips)")
    yield (f"Missing evidence    {s.unassessed} unassessed + {s.assessed} assessed "
           f"= {o.validated} validated")
    yield (f"Output length       {o.low} low, {o.high} high, {o.unassessed} unassessed")
    yield (f"Other decisions     {outcomes['manual_review']} held, "
           f"{_number(outcomes['excluded_low_fps'], 'low-FPS exclusion')}, "
           f"{_number(outcomes['failed'], 'failure')}, "
           f"{_number(summary['newly_incomplete'], 'newly incomplete ID')}")

    if s.sparse:
        yield "\nReview these originals first"
        sparse = {(c.output.row.id, c.output.row.clip): c for c in review.checks if c.sparse}
        for identifier, clips in review.sparse_ids():
            yield _identifier(identifier, clips)
            for key in sorted(clips):
                check = sparse[identifier, key]
                yield f"  clip {quote(key)}   {_evidence(check.output.row, check)}"

    if s.unassessed:
        yield "\nCheck missing or unreliable evidence"
        for c in review.checks:
            if c.reason:
                row = c.output.row
                yield f"ID {quote(row.id)}   clip {quote(row.clip)}   {c.reason}"
                yield "  " + _evidence(row, c)

    if o.low or o.high:
        yield "\nCheck output length against task events"
        for c in review.checks:
            out = c.output
            if out.direction:
                row = out.row
                yield (f"ID {quote(row.id)}   clip {quote(row.clip)}   "
                       f"{out.direction} {out.difference_pct:+.2f}% vs median {out.median:g} "
                       f"({out.peers} peers)")
                yield "  " + _evidence(row, c)

    for outcome, title in (
        ("manual_review", "Awaiting a timing decision"),
        ("excluded_low_fps", "Verify prior low-FPS exclusions"),
        ("failed", "Investigate technical failures"),
    ):
        rows = [r for r in review.rows if r.outcome == outcome]
        if rows:
            yield "\n" + title
        for row in sorted(rows, key=lambda r: (r.id, r.clip)):
            yield (f"ID {quote(row.id)}   clip {quote(row.clip)}   {row.reason} "
                   f"| {row.action()}")
            yield "  " + _evidence(row)

    overrides = summary["overrides"]
    reasons = Counter(c.output.reason for c in review.checks if c.output.reason)
    filtered = summary["pre_normalization_exclusions"]
    yield "\nContext"
    yield "Output length unassessed | " + _counts(reasons)
    holds = [r for r in review.rows if r.outcome == "manual_review"]
    if holds:
        yield f"Held without strict peers | {sum(not r.peer_count for r in holds)}/{len(holds)}"
    yield "Original FPS | " + _rates(review.rows)
    yield "Warnings | " + _counts(Counter(summary["warnings"]))
    yield (f"Overrides | {overrides['configured']} configured, {overrides['applied']} applied, "
           f"{overrides['historical_unknown']} historical unknown")
    yield (f"Filtered before QC | {filtered if filtered is not None else 'unknown'}. "
           "These records cannot be reconstructed here.")


def coverage(verified, selected):
    prefix = "PARTIAL | " if verified < selected else ""
    return f"{prefix}{verified}/{selected} verified"


def _overview(reviews, selected):
    yield coverage(len(reviews), selected) + " | Latest completed runs may differ in time."
    yield "Dataset | Sparse clips | IDs | Unassessed | Held | Low FPS | Failed"
    for review in reviews:
        s = review.sources
        outcomes = review.summary["outcomes"]
        yield (f"{quote(review.summary['dataset'])} | {s.sparse} | {s.ids} | {s.unassessed} | "
               f"{outcomes['manual_review']} | {outcomes['excluded_low_fps']} | "
               f"{outcomes['failed']}")
    flagged = [(review.summary["dataset"], identifier, keys)
               for review in reviews for identifier, keys in review.sparse_ids()]
    if flagged:
        yield "\nReview timing first across verified datasets"
        by_frequency = sorted(flagged, key=lambda item: (-len(item[2]), *item[:2]))
        for dataset, identifier, keys in by_frequency:
            yield f"{quote(dataset)}   {_identifier(identifier, keys)}"


def render_private(reviews, *, selected=None):
    """Single dataset file, private terminal and combined export use the same sections."""
    sections = [] if selected is None else ["\n".join(_overview(reviews, selected))]
    sections.extend("\n".join(_actions(review)) for review in reviews)
    sections.append(
        "Review cue only. Clip endpoints can affect borderline values. The output timeline "
        "may be wrong. Check originals and task events. Counts cannot establish capture rate, "
        "unique frames, timing, clip identity or synchronization. No decisions changed."
    )
    return "\n\n".join(sections)
