---
icon: lucide/book-open
description: Check the project environment and run the synthetic example twice in a temporary workspace.
---

# Getting started

Run two synthetic recordings through SIT-KIT and check that a second pass reuses the validated video.
{ .lead }

## Check your setup { #requirements }

Use a checkout of SIT-KIT with the project environment active. The example uses the same media tools as a study run. It needs no registry, study folders or participant labels.

- **Python 3.12.** Use the installed package and its dependencies, including pandas and PyArrow for the Parquet index.
- **MBP.** Keep the matching MBP checkout at `../mbp`, alongside `sit-kit`. MBP requires Python 3.12 or newer. SIT-KIT pins the environment to the 3.12 series. Poetry installs MBP as an editable dependency, and the loader imports it even for synthetic media.
- **FFmpeg and FFprobe.** Both executables must be on `PATH`. Check them in the same terminal you will use for the example.

```bash
python --version
ffmpeg -version
ffprobe -version
```

If you are starting from source, place the two checkouts side by side. From the SIT-KIT root, use Poetry to select Python 3.12 and install the project. Skip this step if your environment is already installed.

```bash
poetry env use 3.12
poetry install
```

Run the following checks and examples inside that environment. If it is managed by Poetry and inactive, prefix each Python command with `poetry run`, including the repeat command.

```bash
python -c "import pandas, pyarrow; from sit_kit.pipeline.normalize import normalize_dataset"
```

??? info "Required FFmpeg capabilities"

    The fixture generator uses `lavfi` with `testsrc2` and `sine`, plus the `mpeg4` and `aac` encoders. Normalization uses `minterpolate`, `libx264` and `pcm_s16le`. Check your build with `ffmpeg -filters` and `ffmpeg -encoders` if generation or conversion fails.

## Run the example { #run-the-example }

After [checking the prerequisites](#requirements), run the example from the root of your SIT-KIT checkout.

```bash
python examples/normalize_dataset.py
```

The script prints the location of a fresh temporary workspace and generates two MP4 files with audio in `raw/`. Each lasts two seconds. Both filenames end in `_part_2.mp4`, matching the required clip key `"2"` for `PC_ADULT`. The demo supplies just the two synthetic IDs.

[:lucide-download: Download the example source](assets/normalize_dataset.py){ download="normalize_dataset.py" }

!!! note "What this checks"

    These patterns test media handling and quality control (QC). They are too short for SIT phase analysis and cannot establish typical frame counts for a study.

## Inspect the results { #inspect-results }

Open the paths printed by the script before repeating the run. The reports refresh on each pass. Save any comparison copies outside the workspace.

1. In `normalization_summary.json`, confirm `state` is `completed` and `eligible` is 2.
2. In `normalization_report.csv`, read the original frames per second (FPS) in `source_fps`. DEMO01 starts at 25 FPS and produces a validated 30 FPS video. Its `norm_path` is the only output in `index_normalized_DEMO.parquet`.
3. Find DEMO02 in `manual_review.csv`. Its known 10 FPS rate falls below the conversion minimum. Expect `excluded_low_fps` on both passes. If any warnings appear, read the suggested `action` for each one.

Alongside those three printed report paths, look for the private `processed/qc/normalization_review.txt`. Match its run ID to the completed summary.

Expect `0/1 compared, 1 unassessed` on both runs. Only DEMO01 produces a validated output. The [normalized frame-count check](normalization.md#normalized-outputs) needs at least three other IDs with comparable outputs. The [paired source check](normalization.md#source-frames) needs no peers because it compares DEMO01’s own source and output counts.

The demo’s two-second tones cannot demonstrate SIT speech extraction. The first scheduled participant turn in `PC_ADULT` starts at 40 seconds.

## Compare both runs { #compare-runs }

Copy the **command after “Repeat with”** from the terminal and run it from the same checkout. It includes `--reuse` and the absolute path of the demo workspace. Running the first command again creates a different workspace.

| Operation | First run | Repeat |
| :--- | ---: | ---: |
| Synthetic MP4 files generated | 2 | 0 |
| Source probes reused | 0 | 2 |
| Normalization encodes attempted | 1 | 0 |
| Normalized videos reused | 0 | 1 |

Check `activity.probe_hits`, `activity.encoder_attempts` and `activity.normalized_hits` in the summary. DEMO01 changes from `encode` to `cached`. SIT-KIT checks the output again while leaving both sources and the validated MKV intact.

Keep the temporary directory in place and unchanged. If it expires or the script refuses reuse, run without `--reuse` for a fresh demo. Never pass a study directory to the example.

[Learn how to review a skipped recording :lucide-arrow-right:](normalization.md#review-skipped-recordings)
