# Try normalization with synthetic clips

From the checkout root, use the installed SIT-KIT Python 3.12 environment
with its editable sibling `../mbp` and PyArrow. Put `ffmpeg` and `ffprobe` on
`PATH`. FFmpeg needs the `testsrc2` and `sine` sources through `lavfi`, the
`minterpolate` filter and the `mpeg4`, `aac`, `libx264` and `pcm_s16le` encoders.

```sh
python examples/normalize_dataset.py
```

Copy and run the entire **Repeat with** command printed at the end. It adds
`--reuse` and the absolute path of the new temporary workspace. Keep that
folder intact between runs. If it moves, changes or expires, run the first
command again. No study configuration or labels are needed.

| What to expect | First run | Repeat |
| --- | ---: | ---: |
| MP4s generated in `raw/` | 2 | 0 |
| Normalization encodes | 1 | 0 |
| Cached source probes reused | 0 | 2 |
| Cached videos revalidated | 0 | 1 |

Under `processed/`, `index_normalized_DEMO.parquet` lists only DEMO01,
converted from 25 FPS to a 30 FPS MKV. DEMO02's known 10 FPS is below
the 15 FPS minimum. Its exclusion is expected on both runs.

In `processed/qc/`, compare the `activity` counts in `normalization_summary.json`
and the per-clip routes in `normalization_report.csv`. The reports refresh on
each run. `manual_review.csv` includes the exclusion and any clips with
warnings. Follow the `action` column to investigate timing or encoder and
decoder diagnostics. A validated clip with a warning stays in the index.

**Synthetic metadata example.** Suppose a separate video reports `0/0`
for both `avg_frame_rate` and `r_frame_rate`, with no duration available.
SIT-KIT would flag unknown FPS for manual review. Neither demo clip has
this problem.

These two-second patterns with a synthetic tone test media handling only.
They cannot support SIT phase analysis or establish typical frame counts.
