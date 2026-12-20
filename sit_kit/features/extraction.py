"""Write validated feature outputs. For read-only inspection use review_extraction_inputs."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import tempfile

from sit_kit.pipeline.extraction_index import read_index
from sit_kit.pipeline.extraction_inputs import Unavailable, _audio_status, assess, probe_audio
from sit_kit.pipeline.review_normalization import _Parser, _load_registry

from .extraction_review import Run, current_review, publish_review
from .extraction_store import EXISTING, Store, StoreError
from .extraction_tools import ToolError, Tools


def _protocol(cfg):
    """Snapshot the entire effective plan, including roles outside the speech schedule."""
    return (cfg.name, cfg.sit_version.name, Path(cfg.processed).absolute(),
            getattr(cfg, "id_pattern", None),
            tuple((key, tuple((p.name, p.speaker, p.start, p.end) for p in parts))
                  for key, parts in (cfg.parts or {}).items()))


def _progress(label, units):
    if not sys.stderr.isatty() or not units:
        yield from units
        return
    try:
        for i, unit in enumerate(units, 1):
            width = (i - 1) * 20 // len(units)
            print(f"\r{label} [{'#' * width:<20}] {i}/{len(units)}", end="",
                  file=sys.stderr, flush=True)
            yield unit
    finally:
        print("\r" + " " * 60 + "\r", file=sys.stderr, end="", flush=True)


def _cached(unit, history):
    if history is None:
        return False
    unit.record("existing" if history == EXISTING else "conflict", history)
    return True


def _failed(unit, error):
    status = "unavailable" if error.reason == "dependency unavailable" else "failed"
    unit.record(status, error.reason)


class _Jobs:
    """Dispatch only the assessed selection, never an independent read of the index."""

    def __init__(self, cfg, full_protocol, index_reader):
        self.cfg = cfg
        self.protocol = _protocol(cfg)
        self.checked = assess(cfg, index_reader=index_reader)
        if self.checked.pattern is None or self.checked.schedule is None:
            raise Unavailable("extraction requires a filename pattern and effective plan")
        self.root = Path(cfg.processed).absolute()
        self.full_protocol = full_protocol
        self.run = Run(self.checked, full_protocol)
        self.index = self.checked.index
        self.clips = {(c.id, c.clip): c for c in self.checked.clips}
        self.decoded = {(r.id, r.clip): r.output_frames for r in self.checked.pair.rows
                        if r.outcome == "validated" and r.output_frames_origin == "nb_read_frames"}
        self.keys = {pid: [] for pid in self.run.speech}
        self.deferred = set()
        for key in self.run.visual:
            self.keys[key[0]].append(key)
            if full_protocol and self.missing(key):
                self.deferred.add(key[0])
        self.verify()

    def missing(self, key):
        if key not in self.index.files:
            return self.clips[key].issues[0]
        if key in self.index.missing:
            return "indexed file missing or empty"
        return ""

    def verify(self, keys=None):
        if (_protocol(self.cfg) != self.protocol or not self.checked.pair.stable()
                or not self.index.stable(keys)):
            raise Unavailable("inputs or protocol changed during extraction")

    def visual(self, store, tools):
        for key, unit in _progress("OpenFace", self.run.visual.items()):
            if reason := self.missing(key):
                unit.record("missing", reason)
                continue
            if unit.id in self.deferred:
                unit.record("deferred", "full protocol requires all files")
                continue
            path = self.index.files[key]
            target = self.root / "features/openface" / (path.stem + ".csv")
            task = ("openface", *key, target)
            if _cached(unit, store.history(*task)):
                continue
            # A full-protocol run depends on all the other required files as well.
            keys = self.keys[unit.id] if self.full_protocol else [key]
            self.verify(keys)
            try:
                source, unit.warnings = tools.face(path, self.decoded.get(key))
                store.publish(*task, source, lambda: self.verify(keys))
                unit.record("new")
            except ToolError as error:
                _failed(unit, error)
            except StoreError as error:
                _failed(unit, error)
                raise

    def _turns(self, tools, probe, units, keys):
        frames = []
        audio = {}
        for unit in units:
            key = unit.id, unit.clip
            clip = self.clips[key]
            if reason := self.missing(key):
                unit.audio = "input missing"
                unit.record("missing", reason)
                continue
            self.verify(keys)
            if key not in audio:
                audio[key] = _audio_status(self.index, key, clip.turns, True, probe)
                self.run.audio[audio[key]] += 1
            unit.audio = audio[key]
            if clip.outside is None:
                unit.warnings = ("timing unassessed",)
            elif unit.turn.ordinal in clip.outside:
                unit.warnings = ("outside reported duration",)
            if unit.audio == "check failed":
                unit.record("failed", "audio probe failed")
            elif unit.audio == "absent":
                unit.record("missing", "no audio stream")
            elif "outside reported duration" in unit.warnings:
                unit.record("missing", "turn outside reported duration")
            else:
                self.verify(keys)
                try:
                    frame = tools.turn(self.index.files[key], unit.turn)
                    frames.append((frame, unit.turn))
                    unit.record("successful")
                except ToolError as error:
                    _failed(unit, error)
        return frames

    def speech(self, store, tools, probe):
        for pid, units in _progress("openSMILE", self.run.turns.items()):
            aggregate = self.run.speech[pid]
            if not units:
                aggregate.record("no speech")
                continue
            if pid in self.deferred:
                aggregate.record("deferred", "full protocol requires all files")
            else:
                target = self.root / "features/opensmile" / f"{pid}.csv"
                task = ("opensmile", pid, "*", target)
                _cached(aggregate, store.history(*task))
            if aggregate.status != "not run":
                for unit in units:
                    unit.record(aggregate.status, aggregate.reason)
                continue
            keys = self.keys[pid]
            frames = self._turns(tools, probe, units, keys)
            if len(frames) != len(units):
                states = {u.status for u in units}
                if frames:
                    status = "partial"
                elif "failed" in states:
                    status = "failed"
                elif "unavailable" in states:
                    status = "unavailable"
                else:
                    status = "missing"
                aggregate.record(status, f"{len(frames)}/{len(units)} successful, no CSV published")
                continue
            try:
                source = tools.aggregate(frames, pid)
                store.publish(*task, source, lambda: self.verify(keys))
                aggregate.record("complete")
            except ToolError as error:
                _failed(aggregate, error)
            except StoreError as error:
                _failed(aggregate, error)
                raise


def _message(logger, text, error=False):
    if logger is None:
        print(text, file=sys.stderr if error else sys.stdout)
    elif error:
        logger.error(text)
    else:
        logger.info(text)


def extract_features_for_dataset(dataset_cfg, logger, *, full_protocol=False,
                                 index_reader=read_index, audio_probe=probe_audio,
                                 face_factory=None, smile_factory=None):
    """Write checked results. Return a private Run or None if dispatch was refused."""
    try:
        with redirect_stdout(None), redirect_stderr(None):
            jobs = _Jobs(dataset_cfg, full_protocol, index_reader)
            qc = jobs.root / "qc"
            previous = current_review(qc)
    except Unavailable as error:
        _message(logger, f"Extraction unavailable | {error}. No new review.", True)
        return None
    except Exception:
        _message(logger, "Extraction unavailable | check configuration and prior review.", True)
        return None

    run = jobs.run
    try:
        if run.visual:
            with Store(jobs.root, run.dataset) as store, tempfile.TemporaryDirectory(
                    prefix=".extract-", dir=jobs.root) as scratch:
                tools = Tools(Path(scratch), face_factory, smile_factory)
                jobs.visual(store, tools)
                jobs.speech(store, tools, audio_probe)
                for tool, pid, clip in store.changed_artifacts():
                    unit = run.speech[pid] if tool == "opensmile" else run.visual[pid, clip]
                    unit.record("conflict", "artifact or task changed during extraction")
        jobs.verify()
        run.finish()
    except KeyboardInterrupt:
        run.state, run.problem = "interrupted", "Interrupted. Check artifacts before rerunning."
    except (StoreError, Unavailable) as error:
        run.state, run.problem = "stopped", str(error)
    except Exception:
        run.state, run.problem = "stopped", "Execution stopped. Check storage and runtime."

    try:
        publish_review(qc, run, previous, jobs.verify)
    except KeyboardInterrupt:
        run.state = "interrupted"
    except Exception:
        # Never substitute a previous report for one that could not be published.
        if run.state != "interrupted":
            run.state = "stopped"
        run.saved = False
    text = "\n".join(run.summary())
    if not run.saved:
        text += "\nNo new review published. Check inputs and storage. Prior reports are historical."
    else:
        text += f"\nPrivate extraction review updated | run {run.run_id[:12]}"
    _message(logger, text, bool(run.exit_code))
    if run.state == "interrupted":
        raise KeyboardInterrupt
    return run


def main(argv=None, *, registry=None, **options):
    parser = _Parser(prog="python -B -m sit_kit.features.extraction",
                     description=__doc__, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("-d", "--dataset", action="append", metavar="KEY",
                           help="Write features for this registry key. Repeat to select more.")
    selection.add_argument("--all-active", action="store_true", help="Write all active datasets.")
    parser.add_argument("--full-protocol", action="store_true",
                        help="Defer IDs without every required validated file.")
    try:
        args = parser.parse_args(argv)
        if args.dataset and (len(set(args.dataset)) != len(args.dataset)
                             or not all(k.strip() for k in args.dataset)):
            raise ValueError
    except ValueError:
        print("Select distinct -d KEY values or --all-active. See --help.", file=sys.stderr)
        return 2
    try:
        with redirect_stdout(None), redirect_stderr(None):
            if registry is None:
                registry = _load_registry()
            configs = (list(registry.values()) if args.all_active
                       else [registry.get(k) for k in args.dataset])
        names = Counter(n for cfg in configs if isinstance(n := getattr(cfg, "name", None), str))
        completed = 0
        for cfg in configs:
            name = getattr(cfg, "name", None)
            if not isinstance(name, str) or names[name] != 1:
                print("Dataset unavailable or selected twice.", file=sys.stderr)
                continue
            run = extract_features_for_dataset(cfg, None, full_protocol=args.full_protocol, **options)
            completed += int(run is not None and run.exit_code == 0)
        if len(configs) != 1:
            print(f"{completed}/{len(configs)} datasets with complete new coverage.")
        return int(not configs or completed < len(configs))
    except KeyboardInterrupt:
        print("Extraction interrupted.", file=sys.stderr)
        return 130
    except Exception:
        print("Extraction unavailable. Check the registry and storage privately.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
