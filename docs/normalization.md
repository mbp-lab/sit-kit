---
icon: lucide/sliders-horizontal
description: Trace a clip from discovery to the validated index, investigate timing warnings and rerun without losing cached work.
---

# Normalize and review SIT recordings

You’ll have a Parquet index of validated recordings and a quality control (QC) report explaining what happened to each eligible clip.
{ .lead }

[Try the synthetic example](getting-started.md#run-the-example) · [Investigate a skipped or failed recording](#review-skipped-recordings)

## Run a safe example { #safe-example }

Use an installed Python 3.12 checkout with editable sibling MBP, pandas, PyArrow, FFmpeg and FFprobe. See [setup and required codecs](getting-started.md#requirements). Run from the checkout root.

```bash
python examples/normalize_dataset.py
```

This creates a temporary dataset with two synthetic clips. Keep the printed workspace path. To compare reports, save copies **outside** the workspace before using the printed repeat command.

**For a study**, use a separately reviewed, private `SITDatasetConfig` for one dataset. Confirm the dataset name, root, raw and corrected directories, protocol version, filename pattern, label function and expected clip keys. The example uses its own configuration and never consults a study registry.

!!! warning "Before rerunning a study"

    Confirm the original storage is mounted, pause other writers and preserve a restorable snapshot of the entire `processed/` directory. Reports refresh as the run starts. The index can shrink or become empty, and changed recordings can replace previous outputs. A different index name still shares the cache and reports. See [rerun behavior](#rerun) and [recovery steps](#recovery).

```python
from sit_kit.pipeline.normalize import normalize_dataset

# cfg is the approved configuration for one dataset.
index = normalize_dataset(cfg, keep_unlabeled=True)
```

The function returns the index path or `None` if no clips are eligible. It accepts optional `logger` and `out_name` arguments. The paths below assume their defaults.

At INFO or DEBUG, the single-dataset functions print two frame checks after the reports are finalized. A batch shows one row per dataset. You can [review saved runs](#private-review) without normalizing again.

## What needs attention? { #attention }

1. **Check coverage.** Use only completed runs. In a saved batch, `PARTIAL` means the counts cover the verified datasets only. Investigate each unavailable dataset before drawing conclusions. A verified empty dataset had no eligible clips.
2. **Check sparse originals first.** `Sparse` counts validated clips below 15 [source frames per output second](#source-frames). The adjacent ID count tells you how many people are affected in that dataset. Review people flagged on several clip keys first. Check `Src?` for missing or unreliable evidence.
3. **Check output length independently.** `Low` and `High` compare normalized counts with a [peer median](#normalized-outputs). `Out?` includes clips with too few peers. A normal output length can hide sparse originals.
4. **Open the private report** in the dataset’s `processed/qc/` directory. Match the run ID with the completed JSON summary. Look separately at held clips, prior low-FPS exclusions and technical failures. A clip flagged only by a frame check can be absent from `manual_review.csv`.

**Fictional private report excerpt** with two sparse clips for the same person

```text
Review timing       2 validated clips below 15 source frames per output second, 1 ID (1 on multiple clips)
Missing evidence    0 unassessed + 2 assessed = 2 validated
Output length       0 low, 0 high, 2 unassessed
Other decisions     1 held, 0 low-FPS exclusions, 0 failures, 1 newly incomplete ID

Review these originals first
ID "007"   clips "1", "3"
  clip "1"   raw 160 (nb_read_frames) | output 600 at 30 FPS (avg_frame_rate) | source/output s 8.00 | reported 30 (avg_frame_rate) | cached
  clip "3"   raw 180 (nb_read_frames) | output 600 at 30 FPS (avg_frame_rate) | source/output s 9.00 | reported 30 (avg_frame_rate) | encode
```

The reported 30 FPS and the paired counts tell different stories. Check original timestamps, task events and recording order before deciding which analyses can use those clips. **Neither frame check changes validation or the index.**

Before running OpenFace or openSMILE, [check the extraction inputs](extraction.md). A validated clip can remain in the index even when another required clip for that participant is missing.

## Follow the stages { #stages }

### Discover eligible clips

The loader searches `cfg.raw` for WebM, MKV and MP4 files by default. It takes the ID before the first underscore and the final digits after an underscore as the clip key. Both stay strings. For example, `DEMO01_part_2.mp4` yields `DEMO01` and `"2"`.

It keeps protocol keys, then participants with all required keys, then removes blacklisted IDs. The label function must return a table with an `id` column even with the default `keep_unlabeled=True`. Set it to `False` to require membership in that column. Only the resulting rows are **eligible**. Duplicate ID and clip pairs or colliding output stems can then fail QC.

### Read the source rate

FFprobe counts frames and reads stream and container metadata. SIT-KIT uses the first video stream. Frames per second (FPS) describe a rate. A frame count alone gives no duration.

| Priority | `source_fps_origin` | Rule |
| ---: | :--- | :--- |
| 1 | `avg_frame_rate` | Reported average strictly between 1 and 60 FPS |
| 2 | `count_over_duration` | Frame count divided by seconds, strictly between 0.1 and 300 FPS |
| 3 | `r_frame_rate` | Reported rate strictly between 1 and 60 FPS |
| 4 | `unknown` | No usable rate. The `source_fps` cell stays empty. |

The second route is an **estimate**. Inspect `source_frames_origin` and `source_duration_origin`. Reporting prefers counted frames over declared frames, and stream duration over container duration. It can recover a valid display value after an invalid field even when the rate calculation could not. The time base alone supplies no FPS estimate.

### Copy or convert

SIT-KIT checks for a reusable video first. For uncached media it copies a compatible source or considers it for conversion.

- **Copy.** The format check accepts Matroska with H.264 or MPEG-4 video, `yuv420p` and a duration field. Both reported rates (`avg_frame_rate` and `r_frame_rate`) must be nonzero and differ by no more than 0.3 FPS. At least one must be within 0.1 FPS of 30. A copy retains the original streams, including audio.
- **Decide.** If conversion is needed, a known source rate **below 15 FPS** is excluded. Exactly 15 FPS passes this check. An unknown rate requires review unless a [specific override](#override) applies.
- **Encode.** FFmpeg uses motion-compensated interpolation (`minterpolate`) to target a **constant frame rate** (CFR), meaning evenly spaced output frames at 30 FPS. It writes Matroska (`.mkv`) with H.264 via `libx264`, `yuv420p` and, when present, mono 48 kHz signed 16-bit PCM audio.

The 30 FPS constant-rate target applies only when encoding. It cannot establish the original capture rate or clinical suitability.

### Validate and index

SIT-KIT checks the output file and its identity, counts decoded frames with FFprobe and reads output metadata again. It checks for a usable rate, duration, time base and compatible video format. An empty or zero decoded count fails. An uncertain count such as `N/A` or conflicting counts can raise a warning while other checks pass.

A replacement must validate before it takes the final filename. Only `validated` rows enter the index. Validation does not establish synchronization or the completeness of an experimental phase.

## Find your outputs { #outputs }

Look under the dataset root. The **synthetic example** prints the paths to the index and all three main reports. The `normalize_dataset` API returns the index path or `None` if no clips are eligible.

```text
processed/
├── index_normalized_<name>.parquet
├── normalized/<stem>.mkv
├── probes/<stem>.json
├── qc/
│   ├── normalization_summary.json
│   ├── normalization_report.csv
│   ├── normalization_review.txt
│   └── manual_review.csv
├── logs/<name>.log
└── ledger.sqlite
```

**Start with the summary.** Confirm `state` is `completed` and match its `run_id` to the CSV rows. The summary records discovery, eligibility, outcomes, warnings, overrides and cache activity. Completion can include failed clips.

| File | What to use it for |
| :--- | :--- |
| Parquet index | Validated rows in loader order with `id`, `clip`, source `path`, `probe_json`, `norm_path` and `ok=True`. |
| `normalization_report.csv` | One row per eligible clip, including skipped and failed recordings. |
| `normalization_review.txt` | Private action list for this completed run, including cached and empty runs. A new run retires the previous generated view. Keep this file protected. |
| `manual_review.csv` | All unvalidated rows plus validated rows with warnings. Same columns as the full report. |
| `probes/` and `normalized/` | Source metadata and normalized media. Use the current index to select outputs. Older files can remain on disk. |
| `logs/` and `ledger.sqlite` | Detailed tool diagnostics and cached task identities respectively. Registry runs can name the log file by registry key. Keep these, paths and study reports private. |

??? info "Read the CSV fields"

    Locate a row by `run_id`, `dataset`, `sit_version`, `id` and `clip`. Import identifiers as text to preserve leading zeros.

    - **Decision** — `stage`, `outcome`, `reason`, `route`, `probe_hit`, `warnings`, `historical_warnings`, `action`.
    - **Source** — `source_frames`, `source_frames_origin`, `source_duration_s`, `source_duration_origin`, `source_fps`, `source_fps_origin`, `source_resolution`.
    - **Output** — `output_frames`, `output_frames_origin`, `output_probe_frames`, `output_duration_s`, `output_duration_origin`, `output_fps`, `output_fps_origin`.
    - **Review** — `comparison`, `peer_count`, `median_frames`, `p10_frames`, `p90_frames`, `median_duration_s`, `median_fps`, `difference_pct`.
    - **Exception** — `override_candidate`, `override_configured`, `override_applied`, `assumed_fps`.

### Reconcile the counts

In a completed run, add the four outcomes to get `eligible`. The summary counts the gap between `discovered` and `eligible` in `pre_normalization_exclusions`. Clips filtered out before QC have no individual report row. Warning counts overlap outcomes.

**Worked synthetic summary.** Assume neither demo clip raises an additional warning. This illustrates the accounting. Tool diagnostics can vary.

| Summary field | Count | Interpretation |
| :--- | ---: | :--- |
| `discovered` / `eligible` / `processed` | 2 / 2 / 2 | Both clips reach QC. |
| `outcomes.validated` | 1 | DEMO01 enters the index. |
| `outcomes.excluded_low_fps` | 1 | DEMO02 has a known 10 FPS rate. |
| `outcomes.manual_review` / `outcomes.failed` | 0 / 0 | No unknown rate or failed clip. |
| `warning_clips` / `review_rows` | 0 / 1 | The exclusion still needs a review row. |
| `newly_incomplete` | 1 | DEMO02 loses its only required clip. |

### Read progress and inspect a run privately { #private-review }

At INFO or DEBUG, follow the bar on interactive stderr. Batch jobs and terminals without `tqdm` show milestones and a final count. WARNING and higher suppress progress. At 100%, still check for `completed` before using the index. **Cached outputs checked** includes checks that failed.

**Held IDs** need a timing decision. **IDs incomplete after validation** had every required key at eligibility and now lack at least one validated key for any reason. Warned validations still count as present. Each person counts once per dataset, regardless of earlier runs. Interruption leaves the incomplete count unknown.

**Read the two automatic checks.** Each counts every validated clip once, including copies, encodes and cached outputs, even if another clip for the same person was withheld. For example, a fictional run might show

```text
DEMO completed  |  27 files found, 27 eligible clips, 26 validated | Source frames/output s <15: 2 sparse (1 ID), 0 unassessed
Normalized frames | 24/26 compared, 1 low, 1 high, 2 unassessed (±5% of peer median)
```

All 26 have usable paired counts. Two are sparse. Separately, two of the 24 output comparisons flag a length difference. The sets can overlap. A low frame count is separate from a low source FPS exclusion. These review cues have no established scientific cutoff and never change validation, warnings, overrides or index membership.

**Inspect a completed run without displaying IDs.** From the selected dataset’s `processed/qc/` directory, use an environment with SIT-KIT installed. The checks use the schema-v2 JSON summary and full CSV, including pairs created before the text report was introduced. They require no media access.

```bash
python -B -m sit_kit.pipeline.review_normalization --qc-dir .
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --verbose
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --output-qc
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --source-qc
```

The default is a short aggregate. Add `--verbose` for warning counts by outcome, source FPS origins and review CSV coverage. A warning can accompany a validation. For example, a clip with an unusable average rate may still have usable reported FPS.

**Review all active datasets without displaying IDs** from the configured research environment

```bash
python -B -m sit_kit.pipeline.review_normalization --all-active --source-qc
```

Only `--all-active` loads the active registry. It checks each configured dataset name and SIT version against its own latest pair. Runs can have different dates. Missing, duplicate, inconsistent, interrupted or changing inputs are unavailable. Partial coverage or no active configurations returns a nonzero status. These commands write nothing.

!!! warning "Use an authorized private terminal before displaying IDs"

    Terminals may be recorded. Use `--show-ids` only in an authorized private session. This mode refuses pipes and redirected output. Use the separate export option below to save a private report.

**Private timing and action list for one dataset**

```bash
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --source-qc --show-ids
```

**Private timing and action list for all active datasets**

```bash
python -B -m sit_kit.pipeline.review_normalization --all-active --source-qc --show-ids
```

**Private review of flagged and unassessed normalized outputs**

```bash
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --output-qc --show-ids
```

**Private review of withheld originals, failures and low-rate exclusions**

```bash
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --show-ids
```

#### Save a private report { #private-export }

Choose an **existing private directory outside Git** authorized for every included dataset. Replace the example path. Never redirect terminal output to save identifiers.

**Combined export for all active datasets**

```bash
python -B -m sit_kit.pipeline.review_normalization --all-active --source-qc --private-report-dir /approved/private/directory
```

**Regenerate one private view** from a saved pair if automatic publication failed

```bash
python -B -m sit_kit.pipeline.review_normalization --qc-dir . --source-qc --private-report-dir /approved/private/directory
```

Each export creates a new `review-…/` directory (0700) containing `review.txt` (0600). The combined report lists coverage and sparse IDs before the individual runs. It includes only verified results and marks partial coverage. Nothing is exported if none verify. Export leaves the original QC files untouched.

To find the newest normalization export, sort the `review-…/` folders in your chosen directory by modification time, newest first. The names are random. Open `review.txt` privately and confirm the dataset and run ID for each result against its completed summary.

#### Source frames per output second { #source-frames }

For each validated clip, compute **decoded source frames × output FPS ÷ decoded output frames** using that clip’s own measurements. For example, 160 × 30 ÷ 600 = **8.00**. Compare the unrounded result strictly below 15. With the same output, 299 source frames flag, 300 and 301 do not.

For an unchanged copy with equal frame counts, the ratio equals the output FPS and provides no independent check of the original timing. A value just below 15, such as 14.9995, still flags even when the report displays `15.00`.

To find cached clips with a known low source rate, filter the `warnings` column in `manual_review.csv` for `cached_low_fps`. A validated clip can carry this warning without a sparse flag.

Both counts must be positive and come from `nb_read_frames`. The output rate must be positive, finite and have a known origin. Duplicate keys, conflicting counts, uncertain decoding, probe diagnostics and decoder warnings can leave a clip unassessed. Missing source duration alone is acceptable. The calculation needs no peers, duration, nominal source rate or assumed override rate. The report shows the reported or estimated source rate and its origin separately, including unknown rates.

Clip endpoints can put a result just below 15, and the output timeline itself can be wrong. The ratio cannot establish capture rate, unique frames, timing, clip identity or synchronization. Check originals privately before drawing conclusions.

#### Normalized outputs

`--output-qc` shows reference counts per clip and exact output FPS, keeping 29.97 and 30 FPS separate. Add `--show-ids` for flagged and unassessed outputs. Add `--verbose` to that private command to see every validated clip.

The table describes the full reference group. Each target is compared with the **median of at least three other IDs** within this run, dataset, SIT version, clip and output rate. A usable output needs a unique key, a positive decoded count, no conflicting probe count and a known positive output FPS. Reference clips must also be free of timing assumptions and warnings except missing source duration. Warned or overridden outputs with reliable measurements can still be checked.

At a peer median of 600 frames, 570 or fewer flags low and 630 or more flags high. The inclusive ±5% test uses the unrounded difference. The median limits the effect of an extreme peer. Durations are context only. Container (`format`) duration may include audio and is shown separately from video `stream` duration.

Interpolation can produce an ordinary output count from sparse original frames. Differences may suggest truncation, pauses or wrong clip identity. Similar-length swaps and systematic problems can escape detection. Check original task events, recording order and timestamps before any correction.

#### Originals held for timing review

Use `--show-ids` without either QC mode for timing holds, failures and low-rate exclusions. Only holds have copyable `cfg.force_normalize` keys. The reader checks each string pair against the saved candidate. It never changes your configuration. [Review each override individually](#override).

**Strict peers** must be warning-free and have positive source duration. The separate **original frame counts** allow missing duration as the only warning. They use unique validated clips from other people with reported or estimated source FPS, reliable raw counts and no timing assumption. Local P labels separate exact source FPS, resolution and counted (`nb_read_frames`) or declared (`nb_frames`) frames for the same clip. Unknown rate or size can leave multiple plausible profiles.

The last column compares the original count with **half of each matching profile’s unrounded mean**. Each needs at least two other people. Singletons remain visible but are excluded. A missing target count or origin, or no usable group, yields `Unknown`.

For example, a fictional 300-frame original is above half of P1’s mean of 400 and exactly half of P2’s mean of 600. The table shows `Mixed (P2 low)`. Counts alone cannot establish source FPS or synchronization.

## Review skipped recordings { #review-skipped-recordings }

Open `manual_review.csv` and find the ID and clip. Read `outcome`, `stage`, `reason` and `action` together. If the clip is missing here, check the full report and then [discovery and eligibility](#stages).

| Outcome | What to do |
| :--- | :--- |
| <span class="status ok">:lucide-circle-check: Validated</span> | Check any warnings before analysis. The index includes this clip. |
| <span class="status review">:lucide-triangle-alert: Manual review</span> | For `manual_review` with `unknown_fps`, investigate source timing and independent acquisition records. |
| <span class="status review">:lucide-triangle-alert: Excluded</span> | For `excluded_low_fps`, verify the known rate against the original. A timing override cannot bypass it. |
| <span class="status failed">:lucide-circle-x: Failed</span> | For `failed`, use the stage and reason to [choose a recovery step](#recovery). |

Warnings are separated by `|`. A source probe diagnostic, for example, can accompany a validated output. The clip stays in the index and the reviewer sees the warning in both CSVs.

??? info "Interpret warning codes"

    - `missing_source_frames`, `missing_source_duration` and `invalid_…` codes identify absent or unusable metadata. Inspect the reported origins and the source probe.
    - `source_probe_warning`, `encoder_warning`, `decode_warning` and `output_probe_warning` point to tool diagnostics. Inspect the relevant log privately.
    - `uncertain_output_frames` and `output_frame_count_mismatch` warrant a check of the decoded and probed counts.
    - `override_applied`, `historical_override_unknown` and `cached_low_fps` flag timing assumptions or historical reuse. Confirm the recording’s authorization for analysis.

### Work through an unknown rate { #unknown-fps }

**Separate synthetic case.** A fictional clip has 990 counted frames. Both rate fields and both durations are absent. This case is independent of the two executable demo clips.

| Report field | Example value |
| :--- | :--- |
| `id` / `clip` | `0007` / `2` |
| `stage` / `outcome` | `normalize` / `manual_review` |
| `reason` / `warnings` | `unknown_fps` / `missing_source_duration` |
| `source_frames` / `source_frames_origin` | 990 / `nb_read_frames` |
| `source_fps` / `source_duration_s` | Both blank |
| `action` | Check source timing |

**Choose comparable recordings.** SIT-KIT compares review rows with other clips in this run. A peer must be validated, free of warnings, uniquely identified within its dataset, version and clip, and have positive raw frame count, duration and rate. Applied overrides are excluded.

The group matches dataset, SIT version, clip key, exact source FPS and source resolution. An unknown target rate or missing resolution leaves that dimension open. The software uses a distribution only when one profile matches.

**Read the numbers.** The target has 990 frames, 1% below the median of 1,000 across 11 peers. These 25 FPS peers have 950 to 1,050 raw frames in increments of 10. Their durations range from 38 to 42 seconds. The median duration is 40 seconds.

| Peers | P10 frames | Median frames | P90 frames | Target | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 960 | 1,000 | 1,040 | 990 | −1% |

P10 and P90 are the 10th and 90th percentiles. SIT-KIT sorts raw frame counts and interpolates linearly at zero-based position `(n − 1) × p`. Here the positions are 1 and 9. The signed difference is **100 × (990 − 1,000) / 1,000 = −1%**. The report rounds the percentiles and percentage difference to four decimal places.

The `comparison` value is `descriptive|target_rate_unknown|variable_duration`. Even a close count cannot recover the missing duration, frame pacing or audio synchronization. A 990-frame recording could span 39.6 seconds at 25 FPS or 33 seconds at 30 FPS.

- **Several rates or resolutions** produce `inconclusive_multiple_rates` or `inconclusive_multiple_resolutions`. Check capture settings and compare like recordings separately.
- **Variable durations** warrant checking the expected protocol span, pauses and truncation. Avoid treating the percentile range as a pass criterion.
- **No compatible peers** gives `insufficient_no_compatible_peers`. One peer gives `insufficient_single_peer`. A missing target count leaves the difference blank. Seek independent timing evidence in each case.

## Decide on an override { #override }

Withhold approval for the 990-frame example if the only evidence is a nearby median. Check original timestamps, acquisition records, playback, expected duration and alignment with audio or protocol events. Document who reviewed the uncertainty and which analyses can tolerate it.

For a **specific approved unknown-rate conversion**, add the exact string pair from `override_candidate` to that dataset’s private config. Preserve leading zeros and any other approved entries.

```python
cfg.force_normalize.append(("0007", "2"))
```

On an uncached conversion this permits an attempt and records `override_applied=True` and `assumed_fps=30.0`. It leaves `source_fps` blank. It neither sets an FFmpeg input rate nor bypasses validation or a known low rate.

!!! warning "Check timing again after conversion"

    Inspect the outcome, warnings, output rate, frame count, duration and synchronization before downstream use. A validated file can still be unsuitable for timing-sensitive analysis. There is no automatic approval threshold.

## Rerun without surprises { #rerun }

Repeat the same explicit configuration at the original paths. For the demo, use the [printed repeat command](getting-started.md#compare-runs). Leave the ledger, source probes and normalized files together.

1. **Identify the inputs.** SIT-KIT hashes the source bytes. The ledger matches dataset, ID, clip, stage, tool, version and input hash. The latest successful writer must unambiguously own the nonempty artifact at the expected path.
2. **Reuse what matches.** A probe hit reads its JSON. A normalized hit takes the `cached` route before checking conversion eligibility. SIT-KIT hashes the video, checks the applicable prior validation digest and repeats the output count and metadata checks. A cache hit alone does not guarantee validation.
3. **Check the new reports.** Validation records, QC reports and the successful index refresh. The optional `qc/normalization_warnings.json` retains diagnostics tied to matching source bytes and, for output diagnostics, matching video bytes. Restored codes appear in `historical_warnings`.

A new or changed source can require fresh probes and conversion. One missing historical video can be rebuilt. A newly approved exception can reuse its raw probe and proceed to conversion while unchanged videos are revalidated. Compare `activity` in the summary with `probe_hit`, `route` and `outcome` per clip.

**Removing an override does not revoke a cached result.** A matching unknown-rate video can validate again and stay in the index. Both override flags are then false, the source FPS remains blank and `historical_override_unknown` flags the uncertainty. A cached known low rate raises `cached_low_fps`. Review downstream inclusion explicitly.

## Recover from problems { #recovery }

| Symptom | Next check |
| :--- | :--- |
| Unknown FPS | Inspect both declared rates, counted frames and duration. [Compare raw peers](#unknown-fps) before considering an exception. |
| Missing duration | Check stream and container metadata. Source duration can warn even with a usable rate. Missing output duration fails validation. |
| Known low FPS | Confirm the original capture rate. Retain the exclusion if it is correct. |
| FFmpeg failed | For `encode_error`, inspect the clip and local diagnostic. Missing encoders, missing filters, full disks or quotas can interrupt the run. Fix the environment and test the synthetic example first. |
| Report missing or stale | Check the processed root, write permissions, summary state and run IDs. An interrupted run may leave `qc/normalization_partial.csv` with rows recorded before comparisons. |
| Private text report unavailable | Ignore stale text. A text-only failure leaves the completed CSV and JSON intact. [Regenerate a private view](#private-export) from that verified pair. |
| Unexpected processing | Check content changes, names, original mount, ledger and profile. A stale or mismatched artifact needs an identity check. Preserve the files and ledger. |
| Participant missing | Check filename parsing, protocol keys, blacklist and label filtering. For `newly_incomplete`, compare each previously complete ID’s required clips with its validated rows. |

If `state` is `in_progress` or `interrupted`, treat any existing index as historical. When `storage_check_required` is true, inspect `storage_reason`, reconnect the original storage and verify paths before retrying. A missing ledger beside old artifacts, several missing videos or a disconnected indexed cache can stop the run to prevent bulk reprocessing.

**Empty results have two meanings.** Eligible clips with no successes produce an empty index. With zero eligible clips the API returns `None`. After confirmed filtering it can back up a populated index to `qc/index_before_empty_<run_id>.parquet` and empty it. Unexpected loss of previously indexed sources can instead interrupt the run.

Before another batch, [run the synthetic check twice](getting-started.md#run-the-example). Confirm the expected exclusion and zero repeat encodes, then check the storage and configuration of one intended dataset.
