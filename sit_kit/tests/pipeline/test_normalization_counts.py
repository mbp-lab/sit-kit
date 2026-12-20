"""Synthetic count comparisons, independent of any media, files or loader."""

from dataclasses import replace
from statistics import median
from unittest import TestCase

from sit_kit.pipeline.normalization_counts import (
    SourceTotals, check_source, compare_outputs, output_totals, source_totals,
)
from sit_kit.pipeline.normalization_qc import ClipResult


def output(name, count=600, **changes):
    row = ClipResult("DEMO", "V", name, "2", outcome="validated", stage="validate",
                     reason="validation_passed", output_frames=count,
                     output_frames_origin="nb_read_frames", output_fps=30,
                     output_fps_origin="avg_frame_rate")
    return replace(row, **changes)


class OutputCountTests(TestCase):
    def test_inclusive_display_boundaries_before_rounding(self):
        for count, direction in ((570, "Low"), (571, ""), (629, ""), (630, "High")):
            with self.subTest(count=count):
                rows = [output("TARGET", count), *(output(str(i)) for i in range(3))]
                group, = compare_outputs(rows)
                target = group.checks[0]
                self.assertEqual((target.peers, target.median, target.direction),
                                 (3, 600, direction))
                self.assertAlmostEqual(target.difference_pct, (count - 600) / 6)
                self.assertEqual(output_totals([group]).compared, 4)
        # Both percentages display as 5.00% in magnitude but are just inside the band.
        for count in (95001, 104999):
            rows = [output("TARGET", count), *(output(str(i), 100000) for i in range(3))]
            target = compare_outputs(rows)[0].checks[0]
            self.assertEqual(f"{abs(target.difference_pct):.2f}", "5.00")
            self.assertFalse(target.direction)

    def test_remove_self_before_median_with_even_odd_and_extreme_counts(self):
        for values in ([570, 580, 600, 99999], [630, 400, 600, 601, 700], [600] * 6):
            rows = [output(str(i), value) for i, value in enumerate(values)]
            group, = compare_outputs(rows)
            for i, target in enumerate(group.checks):
                expected = median(values[:i] + values[i + 1:])
                self.assertEqual(target.median, expected)
                self.assertEqual(target.peers, len(rows) - 1)
        # Including the target would give 590 and hide its low flag.
        checks = compare_outputs([output(str(i), n)
                                  for i, n in enumerate((570, 580, 600, 99999))])[0].checks
        self.assertEqual(checks[0].direction, "Low")
        self.assertEqual(checks[-1].direction, "High")

    def test_warnings_and_assumptions_can_be_targets_but_never_supply_extra_peers(self):
        rows = [output("A"), output("B"), output("C", warnings=["missing_source_duration"])]
        for changes in (dict(override_applied=True), dict(assumed_fps=30),
                        dict(warnings=["historical_override_unknown"]),
                        dict(warnings=["encoder_warning"]),
                        dict(warnings=["decode_warning"], historical_warnings=["decode_warning"])):
            with self.subTest(changes=changes):
                group, = compare_outputs([*rows, output("TARGET", 630, **changes)])
                self.assertEqual(group.references, [600, 600, 600])
                self.assertEqual(group.checks[-1].direction, "High")
                self.assertTrue(all(c.reason == "insufficient peers" and c.median is None
                                    for c in group.checks[:3]))
                totals = output_totals([group])
                self.assertEqual((totals.validated, totals.compared, totals.unassessed), (4, 1, 3))

    def test_unreliable_measurements_and_duplicates_are_accounted_for(self):
        targets = [
            output("DUP"), output("DUP"),
            output("NOCOUNT", None, output_probe_frames=600, source_frames=600),
            output("UNSURE", warnings=["uncertain_output_frames"]),
            output("CONFLICT", output_probe_frames=599),
            output("HISTORY", warnings=["output_frame_count_mismatch"],
                   historical_warnings=["output_frame_count_mismatch"]),
            output("NOORIGIN", output_frames_origin=""),
            output("NOFPS", output_fps=None), output("INFINITE", output_fps=float("inf")),
            output("NORATEORIGIN", output_fps_origin=""),
        ]
        rows = [*targets, *(output(str(i)) for i in range(4)), output("FAIL", outcome="failed")]
        groups = compare_outputs(rows)
        totals = output_totals(groups)
        self.assertEqual(totals.validated, len(targets) + 4)
        self.assertEqual(totals.compared, 4)
        self.assertEqual(totals.unassessed, len(targets))
        self.assertEqual(sum(len(g.references) for g in groups), 4)
        for group in groups:
            for check in group.checks:
                if check.row in targets:
                    self.assertTrue(check.reason)
                    self.assertIsNone(check.difference_pct)
                    self.assertFalse(check.direction)

    def test_exact_profiles_and_unique_people_are_local_to_each_clip(self):
        rows = [output(str(i), source_fps=rate, output_duration_origin=origin)
                for i, (rate, origin) in enumerate(((15, "format"), (20, "stream"),
                                                    (20.083, "stream"), (30.303, "format")))]
        others = [replace(rows[0], **change) for change in (
            dict(clip="3"), dict(dataset="SECOND"), dict(sit_version="OTHER"),
        )]
        others.append(output("NEAR", output_fps=29.97))
        groups = compare_outputs(rows + others)
        self.assertEqual(sorted(len(g.references) for g in groups), [1, 1, 1, 1, 4])
        self.assertEqual(output_totals(groups).compared, 4)
        self.assertEqual(output_totals(groups).unassessed, 4)
        self.assertEqual(output_totals([]).validated, 0)


class SourceFrameTests(TestCase):
    def setUp(self):
        self.row = output("007", source_frames=160, source_frames_origin="nb_read_frames",
                          source_fps=30, source_fps_origin="avg_frame_rate",
                          output_duration_s=500, output_duration_origin="format")

    def check(self, **changes):
        group, = compare_outputs([replace(self.row, **changes)])
        return check_source(group.checks[0])

    def test_sparse_original_at_peer_median_and_long_output_at_ordinary_ratio(self):
        long = replace(self.row, id="LONG", source_frames=750, output_frames=900)
        peers = [replace(self.row, id=str(i), source_frames=500) for i in range(3)]
        group, = compare_outputs([self.row, long, *peers])
        target, other, *_ = [check_source(c) for c in group.checks]
        self.assertEqual((target.output.median, target.output.direction), (600, ""))
        self.assertEqual((target.ratio, target.sparse), (8, True))
        self.assertEqual((other.ratio, other.sparse, other.output.direction), (25, False, "High"))

    def test_strict_boundary_uses_paired_counts_and_actual_fps_without_rounding(self):
        for raw in (299, 300, 301):
            c = self.check(source_frames=raw)
            self.assertEqual(c.sparse, raw == 299)
            self.assertEqual(c.output.reason, "insufficient peers")
        for rate, raw, count in ((24, 375, 600), (29.97, 1000, 1998), (30, 50000, 100000)):
            with self.subTest(rate=rate):
                c = self.check(output_fps=rate, source_frames=raw, output_frames=count)
                self.assertEqual(c.ratio, 15)
                self.assertFalse(c.sparse)
                below = self.check(output_fps=rate, source_frames=raw-1, output_frames=count)
                self.assertTrue(below.sparse)
        self.assertEqual(f"{below.ratio:.2f}", "15.00")

    def test_unknown_rate_duration_overrides_and_cache_do_not_replace_measured_counts(self):
        for changes in (
            dict(route="copy", warnings=["missing_source_duration"]),
            dict(route="cached", warnings=["historical_override_unknown"]),
            dict(route="encode", override_applied=True, assumed_fps=30,
                 warnings=["override_applied", "missing_source_duration"]),
        ):
            c = self.check(source_fps=None, source_fps_origin="unknown", **changes)
            self.assertTrue(c.sparse)
            self.assertEqual(c.ratio, 8)

    def test_unreliable_measurements_never_use_a_fallback(self):
        for changes in (
            dict(id=""), dict(source_frames=0), dict(source_frames=None),
            dict(source_frames_origin="nb_frames"), dict(source_frames_origin=""),
            dict(output_frames=None, output_probe_frames=600), dict(output_frames_origin=""),
            dict(output_probe_frames=599), dict(output_fps=0), dict(output_fps=None),
            dict(output_fps=float("nan")), dict(output_fps=float("inf")),
            dict(output_fps_origin=""), dict(warnings=["uncertain_output_frames"]),
            dict(warnings=["output_frame_count_mismatch"]),
            dict(warnings=["invalid_nb_read_frames"]),
        ):
            with self.subTest(changes=changes):
                c = self.check(**changes)
                self.assertTrue(c.reason)
                self.assertFalse(c.sparse)
                self.assertIsNone(c.ratio)
        for code in ("source_probe_warning", "output_probe_warning", "decode_warning"):
            self.assertEqual(self.check(warnings=[code]).reason, code)
            self.assertEqual(self.check(historical_warnings=[code]).reason, code)

    def test_repeated_distinct_keys_and_duplicate_rows_reconcile_with_validation(self):
        duplicate = replace(self.row, clip="3")
        rows = [self.row, replace(self.row, clip="1"), duplicate, duplicate,
                replace(self.row, id="008"), replace(self.row, id="009", source_frames=400),
                replace(self.row, id="010", outcome="excluded_low_fps")]
        groups = compare_outputs(rows)
        checks = [check_source(c) for group in groups for c in group.checks]
        totals = source_totals(checks)
        self.assertEqual(totals, SourceTotals(4, 2, 3, 2, 1))
        self.assertEqual(totals.assessed + totals.unassessed, output_totals(groups).validated)
        self.assertEqual(sum("duplicate key" in c.reason for c in checks), 2)
