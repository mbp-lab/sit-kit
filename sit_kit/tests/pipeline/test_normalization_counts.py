"""Synthetic count comparisons, independent of any media, files or loader."""

from dataclasses import replace
from statistics import median
from unittest import TestCase

from sit_kit.pipeline.normalization_counts import compare_outputs, output_totals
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
