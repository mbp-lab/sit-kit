"""Stderr feedback for recorded clips, independent of report publication."""

from collections import Counter
import logging
import os
import sys
from time import monotonic

from .normalization_console import FAILURE_REASONS, dataset_label


class ClipProgress:
    def __init__(self, total, logger, dataset=""):
        self.total = total
        self.prefix = f"[{dataset_label(dataset)}] " if dataset else ""
        self.enabled = total > 0 and logger.isEnabledFor(logging.INFO)
        self.notify = logger.isEnabledFor(logging.ERROR)
        self.stream = sys.stderr
        self.bar = None
        self.counts = Counter()
        self.hits = self.processed = 0
        self.last_printed = None
        # At most ten redirected progress lines, even for long batches.
        self.step = max(100, (total + 9) // 10)

    def __enter__(self):
        self.start = monotonic()
        if not self.enabled or not getattr(self.stream, "isatty", lambda: False)():
            return self
        try:
            from tqdm import tqdm
        except ImportError:
            return self

        try:
            width = os.get_terminal_size(self.stream.fileno()).columns or 80
        except (AttributeError, OSError, ValueError):
            width = 80
        layout = "{n_fmt}/{total_fmt} {percentage:3.0f}% |{bar}|"
        if width >= 40:
            layout += " {elapsed} ETA {remaining}"
        self.show_counts = width >= 60 + 6 * len(str(self.total))
        if self.show_counts:
            layout += "{postfix}"
        self.bar = tqdm(total=self.total, file=self.stream, ncols=width, bar_format=layout)
        return self

    def _counts(self):
        return (f"ok={self.counts['validated']} held={self.counts['manual_review']} "
                f"failed={self.counts['failed']} cached={self.hits}")

    def _milestone(self):
        n = self.processed
        elapsed = monotonic() - self.start
        eta = f" ETA {elapsed * (self.total - n) / n:.0f}s" if 0 < n < self.total else ""
        print(f"{self.prefix}{n}/{self.total} processed ({100 * n // self.total}%) "
              f"{elapsed:.0f}s elapsed{eta} {self._counts()}", file=self.stream, flush=True)
        self.last_printed = n

    def record(self, result):
        """Call once after the journal accepts each row, before any early exit."""
        if self.notify and result.outcome == "failed":
            self.notify = False
            code = result.reason
            detail = f" ({code})" if code in FAILURE_REASONS else ""
            message = f"{self.prefix}Clip failure{detail}. See processed/qc/."
            if self.bar is None:
                print(message, file=self.stream, flush=True)
            else:
                self.bar.write(message, file=self.stream)

        if not self.enabled:
            return
        self.processed += 1
        self.counts[result.outcome] += 1
        self.hits += result.route == "cached"
        if self.bar is not None:
            if self.show_counts:
                self.bar.set_postfix_str(self._counts(), refresh=False)
            self.bar.update(1)
        elif self.processed % self.step == 0:
            self._milestone()

    def __exit__(self, *exc):
        if self.bar is not None:
            self.bar.close()
        elif self.enabled and self.processed != self.last_printed:
            self._milestone()
