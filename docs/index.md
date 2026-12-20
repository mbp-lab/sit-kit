---
icon: lucide/house
description: Run a two-clip example, review normalization and check which clips and speaking turns produced features.
---

# SIT-KIT documentation

Prepare Simulated Interaction Task (SIT) recordings for analysis. Check which eligible clips passed normalization and investigate warnings, exclusions and failures.
{ .lead }

<div class="routes" markdown="1">

[Run the example :lucide-arrow-right:](getting-started.md#run-the-example){ .md-button .md-button--primary }
[Review skipped recordings :lucide-arrow-right:](normalization.md#review-skipped-recordings)

</div>

## Normalization workflow { #workflow }

<figure class="workflow" role="img" aria-label="SIT-KIT reads metadata from raw clips, normalizes eligible videos and validates the results. The index lists validated clips. The review report lists exceptions, including validated clips with warnings." markdown="1">

- :lucide-film: Raw clips
- :lucide-file-search: Metadata
- :lucide-audio-lines: Normalize
- :lucide-shield-check: Validate

<div class="outputs" markdown="1">

:lucide-table-2: Index

:lucide-clipboard-list: Review report

</div>
</figure>

Only validated clips enter the index. A clip with a warning can appear in **both** the index and the review report. If a clip is missing from the full report, check [discovery and eligibility](normalization.md#stages).

[Check clips and audio before extraction](extraction.md). After running OpenFace and openSMILE, [review which clips and speaking turns produced features](extraction.md#extraction-review).

## Try two synthetic clips { #synthetic-clips }

Run from an [installed checkout](getting-started.md#requirements). The example uses a fresh temporary folder and no study data.

```bash
python examples/normalize_dataset.py
```

The example generates two short videos with a synthetic tone. Their source rates are measured in frames per second (FPS).

| Clip | Source | Outcome | Result |
| :--- | ---: | :--- | :--- |
| `DEMO01` | 25 FPS | <span class="status ok">:lucide-circle-check: Validated</span> | 30 FPS MKV |
| `DEMO02` | 10 FPS | <span class="status review">:lucide-triangle-alert: Excluded</span> | Below 15 FPS minimum |

## Check the repeat run { #repeat }

Use the printed `--reuse` command to repeat the example. Expect two cached source probes, one revalidated video and zero new normalization encodes.

[Compare both runs :lucide-arrow-right:](getting-started.md#compare-runs)
