---
icon: lucide/list-checks
description: Check normalized clips and audio, run OpenFace and openSMILE, and review which clips and speaking turns produced results.
---

# Before feature extraction

Check which clips are available and which speaking turns they cover. After inspection, you can [write features](#write-features) and [review the results](#extraction-review).
{ .lead }

The commands require an [installed checkout](getting-started.md#requirements) and a configured dataset registry. Replace the fictional key `DEMO` with an approved key. Without a registry, [try the synthetic workspace in Python](#synthetic-workspace).

## Inspect inputs without writing { #inspect-inputs }

Check one dataset. Repeat `-d` to select more.

```bash
python -B -m sit_kit.pipeline.review_extraction_inputs \
  -d DEMO
```

Check every active dataset.

```bash
python -B -m sit_kit.pipeline.review_extraction_inputs \
  --all-active
```

Both commands check the index, completed normalization reports and file metadata. They leave the dataset unchanged and do not open the videos.

## Read the result { #read-result }

**Fictional example.** Three people each need six clips. Normalization held clip 4 for one person. The [optional audio check](#audio-streams) finds a different file without audio.

| Measure | What the check found |
| :--- | :--- |
| QC completeness | 2 IDs have every required clip validated. 1 ID is partial. |
| Files available now | 17 of 18 required files are indexed and present. |
| Participant turns | 8 of 9 scheduled turns are indexed. The held clip cost one turn. |
| Audio streams | 7 of 8 checked files have audio. 1 lacks a stream. |
| Feature results | Still unknown. Only extraction can return measurements. |

A QC-complete ID can lose a file on disk after normalization. A partner-only clip contributes no participant turns. In `PC_ADULT`, one clip contains all three participant turns.

| Finding | What to do next |
| :--- | :--- |
| Partial or no validated clips | Check [normalization decisions](normalization.md#attention) for the missing keys. Decide whether the remaining clips suit the analysis. |
| Indexed file missing or empty | Check the storage mount and the selected run before using the index. |
| No audio stream | Confirm the intended recording and audio track privately. A missing stream differs from silence. |
| Audio check failed | Audio is unknown. Check FFprobe availability, access and file integrity. |
| Sparse source or unusual output length | Inspect [the two frame checks](normalization.md#source-frames) and compare originals with task events. Unassessed means evidence is insufficient. |
| Index, filename or plan mismatch | Pause extraction. Check the dataset, filename pattern, clip keys, speaker spelling and completed QC run together. |

## Check audio streams { #audio-streams }

Only use this option when authorized to inspect the normalized media.

```bash
python -B -m sit_kit.pipeline.review_extraction_inputs \
  --all-active \
  --check-audio
```

FFprobe checks stream types once per available indexed file with scheduled participant turns. A stream can exist even if no speech is audible or a turn falls outside the recording. A turn beyond the reported duration warrants review. Stream presence cannot confirm interval coverage or successful extraction.

## Inspect exact keys privately { #private-inputs }

!!! warning "Use an authorized private terminal or directory"

    IDs, clip keys, intervals and reports are sensitive. Terminals may be recorded. The private terminal view refuses redirection. Never paste identifying results into a chat.

**Show one dataset in a private terminal**

```bash
python -B -m sit_kit.pipeline.review_extraction_inputs \
  -d DEMO \
  --check-audio \
  --show-ids
```

**Save a private input report for all active datasets**

Replace the example path with an existing directory outside Git and the datasets, approved for every included study. Omit `--check-audio` for a metadata-only review.

```bash
python -B -m sit_kit.pipeline.review_extraction_inputs \
  --all-active \
  --check-audio \
  --private-report-dir \
  /approved/private/directory
```

Look for the printed `review-…/review.txt` suffix under your chosen directory. Each export creates a new private folder. Unavailable datasets contribute no private rows. Nothing is exported if none verify.

## Write feature files { #write-features }

!!! warning "These commands write to the dataset"

    Choose one policy below. Both run extractors, check audio for new speech work, write feature files, update the task ledger and create private reports. Use an authorized workspace with OpenFace, openSMILE and FFprobe available.

**Process available validated clips.** By default, OpenFace can still process a clip when another clip is missing or speech extraction fails.

```bash
python -B -m sit_kit.features.extraction \
  -d DEMO
```

**Require the full protocol.** Defer new work for any ID missing a required validated file, including a partner-only clip. Deferral leaves the cohort and existing results intact.

```bash
python -B -m sit_kit.features.extraction \
  -d DEMO \
  --full-protocol
```

For an approved batch, replace `-d DEMO` with `--all-active`. Both policies check the normalization run, index and protocol. Extraction requires the original ledger and a filename pattern that maps each normalized file to the indexed ID and clip.

- **OpenFace** writes one CSV per successful clip under `processed/features/openface/`. Review frame-count differences, irregular frame keys and tracking failures separately. A CSV row for every frame does not guarantee a face was detected in every frame.
- **openSMILE** writes `processed/features/opensmile/<id>.csv` only when every scheduled participant turn returns a valid row of eGeMAPSv02 functionals. An interval beyond a reliable duration blocks completion. Unknown timing remains a warning. A plan with no participant turns needs no speech file.

## Review extraction results { #extraction-review }

Open `processed/qc/extraction_review.txt` privately. Check the extraction run ID, source normalization run ID, scope and state. Read **Exceptions and next actions** first, then **Coverage and warnings**.

The header identifies the current private `extraction-<run-id>.json` in the same folder. It holds the report text and separate outcomes for each clip, turn and participant aggregate. If input verification or report publication fails, the previous report can still be present. Treat it as historical.

**Fictional example.** Two people each have one `PC_ADULT` clip. Both OpenFace jobs succeed. The middle speech turn fails for `DEMO01`.

| Report item | Interpretation |
| :--- | :--- |
| DEMO01, clip 2, participant #4, joy, 97–123 s | Check this interval for the reported error. The ordinal counts partner turns too. |
| Partial aggregate for DEMO01 | 2/3 turns succeeded. Those rows count towards coverage. There is no new speech CSV or `done` entry for this ID. |
| 5/6 successful turns, 1/2 complete IDs | The other ID has all three turns and one complete speech CSV. Both visual files remain available. |

If a tool is unavailable, check the installed environment before investigating individual recordings. If a ledger update failed after writing a file, inspect both the file and the task record privately.

**On a rerun**, an existing `done` entry and its expected nonempty file can appear as **existing, coverage unverified**. SIT-KIT preserves the file and skips the extractor. Missing files, failed entries, conflicting histories and files without a matching entry also stay untouched pending review.

!!! warning "Historical aggregates can still reach feature preparation"

    Older speech CSVs marked `done` can contain only some turns. Preparation still reads historical `done` entries. The extraction report does not filter those tables. Verify the selected IDs, clips and turn coverage before using an aggregate in an analysis.

## Check coverage and status { #coverage }

- **Inspection** returns `0` when the check completed. Held clips, an absent audio stream and frame flags can still need attention. A status of `1` indicates incomplete verification, an unknown plan, missing files or a failed check.
- **Extraction** returns `0` for a complete run with a saved report. A status of `1` needs review. **Incomplete** covers missing inputs, absent streams, out-of-range turns, deferrals, conflicts and preserved work with unverified coverage. **Execution errors** include unavailable tools, failed probes and extractor failures.
- **Both commands** use `2` for invalid options and `130` for interruption. A failed private input export also returns `2`.

??? info "What the input check verifies"

    SIT-KIT compares the completed schema-v2 JSON and full CSV with the default `processed/index_normalized_<name>.parquet`. It checks the six-column schema, exact validated ID and clip keys, true validation flags and distinct files under `processed/normalized/`. When configured, `id_pattern` must recover the same ID and clip from each filename stem. The index carries neither run IDs nor media digests, so matching keys and names leave byte identity unverified.

    Completeness uses the effective configuration’s required keys for every eligible ID, including those with no surviving clips. A run with zero eligible clips can lack an index. A run with eligible clips and zero successes needs an empty index. Warning counts cover all eligible rows and can overlap other findings.

    Participant turns retain their position in the full clip plan, label, speaker and bounds, including an open end. Repeated labels can represent different turns. New speech rows follow index order across clips and protocol order within a clip.

## Try the synthetic workspace { #synthetic-workspace }

Use the workspace printed by the [two-clip demo](getting-started.md#run-the-example) in the installed environment. This Python example checks the default filename pattern and probes the generated audio. It needs no registry and writes no files.

```python
from pathlib import Path
from sit_kit.data.loader import SITDatasetConfig
from sit_kit.data.types import SITVersion
from sit_kit.pipeline.extraction_inputs import assess

demo = Path(input("Synthetic workspace directory: "))
cfg = SITDatasetConfig(
    name="DEMO",
    path=demo,
    raw=demo / "raw",
    corrected=demo / "processed" / "corrected",
    sit_version=SITVersion.PC_ADULT,
    label_fn=None,
)
result = assess(cfg, check_audio=True)
clip, = [c for c in result.clips if c.indexed]
print(clip.audio, clip.outside)
turns = sum(len(c.turns) for c in result.clips)
print(turns, "scheduled turns")
```

Expect one indexed clip with audio and six scheduled turns across the two IDs. Intervals `(2, 4, 6)` on the indexed clip fall outside the two-second demo tone. The first participant turn starts at 40 seconds. Normalization withheld the other clip and its three turns.
