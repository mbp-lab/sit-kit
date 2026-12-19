"""Run SIT-KIT normalization on two generated test patterns with synthetic audio."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import tempfile


RATES = {"DEMO01": 25, "DEMO02": 10}
PREFIX = "sit-kit-demo-"
MARKER = ".sit-kit-normalization-v1.json"
REFUSAL = "Not an intact demo workspace. Run without --reuse to create a fresh one."


def generate_sources(raw):
    raw.mkdir()
    for participant, fps in RATES.items():
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-n",
            "-f", "lavfi", "-i", f"testsrc2=size=96x64:rate={fps}:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v", "mpeg4", "-threads:v", "1", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(raw / f"{participant}_part_2.mp4"),
        ], check=True)


def require_regular_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(REFUSAL)


def inventory(root, expected=None):
    """Check only the demo tree. Reject additions before reading or descending into them."""
    entries = {}
    for parent, directories, files in root.walk():
        for name in directories + files:
            path = parent / name
            if path == root / MARKER:
                continue
            key = path.relative_to(root).as_posix()
            is_dir = name in directories
            if expected is not None and (key not in expected or (expected[key] is None) != is_dir):
                raise ValueError(REFUSAL)
            if is_dir:
                entries[key] = None
            else:
                require_regular_file(path)
                with path.open("rb") as stream:
                    entries[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return entries


def check_workspace(root, temp_dir):
    # Check provenance before listing anything. The ledger also requires the original paths.
    if root.parent != temp_dir or not root.name.startswith(PREFIX) or root.is_symlink():
        raise ValueError(REFUSAL)
    marker = root / MARKER
    require_regular_file(marker)
    saved = json.loads(marker.read_text())
    if not isinstance(saved, dict) or saved.get("workspace") != str(root):
        raise ValueError(REFUSAL)
    expected = saved.get("entries")
    sources = {f"raw/{participant}_part_2.mp4" for participant in RATES}
    if (
        not isinstance(expected, dict)
        or {key for key in expected if key.startswith("raw/")} != sources
        or not all(isinstance(expected[key], str) for key in sources)
        or inventory(root, expected) != expected
    ):
        raise ValueError(REFUSAL)


def show_results(cfg, index):
    qc = cfg.processed / "qc"
    summary = json.loads((qc / "normalization_summary.json").read_text())
    print(f"Summary    {qc / 'normalization_summary.json'}")
    print(f"All clips  {qc / 'normalization_report.csv'}")
    print(f"Review     {qc / 'manual_review.csv'}")
    with (qc / "normalization_report.csv").open(newline="", encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["id"])
    for row in rows:
        print("{id}  {source_fps} FPS  {outcome}  {route}".format(**row).rstrip())
        if row["warnings"]:
            print(f"  {row['warnings']}  {row['action']}")
    outcomes = [(row["id"], row["outcome"]) for row in rows]
    expected = [("DEMO01", "validated"), ("DEMO02", "excluded_low_fps")]
    if summary["state"] != "completed" or index is None or outcomes != expected:
        raise SystemExit("Unexpected demo outcome. Check the reports and FFmpeg support for "
                         "minterpolate and libx264. Run again without --reuse.")
    print(f"Index      {index}")
    activity = summary["activity"]
    print(f"Normalization encodes {activity['encoder_attempts']} | "
          f"Reused outputs {activity['normalized_hits']} | "
          f"Clips with warnings {summary['warning_clips']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", type=Path, metavar="WORKSPACE",
                        help="Repeat a successful run using its printed workspace path.")
    args = parser.parse_args(argv)
    missing = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if missing:
        parser.error(f"Missing {', '.join(missing)}. Put both FFmpeg and FFprobe on PATH.")
    temp_dir = Path(tempfile.gettempdir()).resolve()
    if args.reuse:
        try:
            check_workspace(args.reuse, temp_dir)
        except (OSError, ValueError):
            parser.error(REFUSAL)

    try:
        import pandas as pd
        from sit_kit.data import SITDatasetConfig, SITVersion
        from sit_kit.pipeline.normalize import normalize_dataset
    except ImportError as error:
        parser.error(f"Use the installed SIT-KIT Python 3.12 environment ({error}).")

    root = args.reuse or Path(tempfile.mkdtemp(prefix=PREFIX, dir=temp_dir))
    print(f"Workspace  {root}", flush=True)
    cfg = SITDatasetConfig(
        name="DEMO", path=root, raw=root / "raw", corrected=root / "processed" / "corrected",
        sit_version=SITVersion.PC_ADULT, label_fn=lambda: pd.DataFrame({"id": list(RATES)}),
    )
    if not args.reuse:
        try:
            generate_sources(cfg.raw)
        except subprocess.CalledProcessError:
            parser.error("Fixture generation failed. Check FFmpeg lavfi, MPEG-4 and AAC support.")

    index = normalize_dataset(cfg, keep_unlabeled=True)
    show_results(cfg, index)

    # Seal only a successful run. Reports, logs and the ledger can change on each pass.
    manifest = {"workspace": str(root), "entries": inventory(root)}
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as marker:
        json.dump(manifest, marker)
    Path(marker.name).replace(root / MARKER)
    command = ["python", "examples/normalize_dataset.py", "--reuse", str(root)]
    print("Repeat with", shlex.join(command))


if __name__ == "__main__":
    main()
